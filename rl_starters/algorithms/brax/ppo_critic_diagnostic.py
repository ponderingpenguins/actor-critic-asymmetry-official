"""Fit PPO critics to shared trajectories and compare the resulting policy updates."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import msgpack_restore

from rl_starters.algorithms.brax.ppo_brax import (
    ActorCritic,
    count_params,
    make_dummy_observation,
    make_env,
    normalize_observation,
    split_params,
)


class Rollouts(NamedTuple):
    obs: dict | jax.Array
    action: jax.Array
    log_prob: jax.Array
    reward: jax.Array
    done: jax.Array
    valid: jax.Array


def compute_gae(reward, done, value, gamma, gae_lambda):
    def step(carry, transition):
        gae, next_value = carry
        reward, done, value = transition
        discount = gamma * (1.0 - done)
        delta = reward + discount * next_value - value
        gae = delta + discount * gae_lambda * gae
        return (gae, value), gae

    # These trajectories end at the diagnostic horizon, so the final bootstrap is zero.
    initial = jnp.zeros_like(value[0])
    _, advantages = jax.lax.scan(step, (initial, initial), (reward, done, value), reverse=True)
    return advantages


def make_collector(network, critic_params, env_context, obs_stats, horizon):
    env, env_params = env_context.eval_env, env_context.env_params

    @jax.jit(static_argnames=("episodes", "deterministic"))
    def collect(actor_params, key, episodes, deterministic=False):
        params = {"params": {**actor_params, **critic_params}}
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(jax.random.split(reset_key, episodes), env_params)

        def step(carry, _):
            obs, state, ended, key = carry
            key, action_key, env_key = jax.random.split(key, 3)
            normalized = normalize_observation(obs, obs_stats)
            policy, _ = network.apply(params, normalized)
            action = policy.mode() if deterministic else policy.sample(seed=action_key)
            next_obs, next_state, reward, done, _ = env.step(
                jax.random.split(env_key, episodes), state, action, env_params
            )
            sample = Rollouts(normalized, action, policy.log_prob(action), reward, done, ~ended)
            return (next_obs, next_state, ended | done, key), sample

        _, rollouts = jax.lax.scan(
            step, (obs, state, jnp.zeros(episodes, dtype=bool), key), None, length=horizon
        )
        return rollouts

    return collect


def return_to_go(rollouts, gamma, reward_scale):
    reward = jnp.where(rollouts.valid, rollouts.reward / reward_scale, 0)
    zeros = jnp.zeros_like(reward)
    return compute_gae(reward, rollouts.done, zeros, gamma, 1.0)


def valid_indices(rollouts):
    return np.flatnonzero(np.asarray(rollouts.valid).ravel())


def take_transitions(tree, indices, rollout_shape):
    return jax.tree.map(
        lambda value: value.reshape((-1, *value.shape[len(rollout_shape):]))[indices],
        tree,
    )


def network_optimizer(config):
    return optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(config["LR"], eps=1e-5),
    )


def fit_critic(network, actor_params, initial_params, obs, targets, indices, config):
    optimizer = network_optimizer(config)

    def update(carry, batch_indices):
        params, state = carry
        batch_obs = jax.tree.map(lambda value: value[batch_indices], obs)

        def loss(critic_params):
            _, values = network.apply({"params": {**actor_params, **critic_params}}, batch_obs)
            return 0.5 * jnp.square(values - targets[batch_indices]).mean()

        grads = jax.grad(loss)(params)
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), None

    @jax.jit
    def fit(params, state, batches):
        (params, _), _ = jax.lax.scan(update, (params, state), batches)
        return params

    return fit(initial_params, optimizer.init(initial_params), indices)


def make_actor_updater(network, frozen_actor, critic_params, rollouts, batches, config):
    optimizer = network_optimizer(config)
    obs, action, old_log_prob = take_transitions(
        (rollouts.obs, rollouts.action, rollouts.log_prob), batches, rollouts.reward.shape
    )

    def update(carry, minibatch):
        params, state = carry
        obs, action, old_log_prob, adv = minibatch

        def loss(actor_params):
            policy, _ = network.apply({"params": {**actor_params, **critic_params}}, obs)
            normalized = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = jnp.exp(policy.log_prob(action) - old_log_prob)
            clip_eps = config["CLIP_EPS"]
            clipped_ratio = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            objective = -jnp.minimum(ratio * normalized, clipped_ratio * normalized).mean()
            return objective - config["ENT_COEF"] * policy.entropy().mean()

        grads = jax.grad(loss)(params)
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), None

    @jax.jit
    def train(params, state, minibatches):
        (params, _), _ = jax.lax.scan(update, (params, state), minibatches)
        return params

    initial_state = optimizer.init(frozen_actor)

    def update_actor(advantages):
        adv = advantages.ravel()[batches]
        return train(frozen_actor, initial_state, (obs, action, old_log_prob, adv))

    return update_actor


def value_predictions(network, actor, critic, rollouts):
    _, value = network.apply({"params": {**actor, **critic}}, rollouts.obs)
    return jnp.where(rollouts.valid, value, 0)


def critic_advantages(values, rollouts, config, reward_scale):
    reward = jnp.where(rollouts.valid, rollouts.reward / reward_scale, 0)
    return compute_gae(
        reward, rollouts.done, values, config["GAMMA"], config["GAE_LAMBDA"],
    )


def make_policy_kl(network, frozen_actor, critic, obs):
    old_policy, _ = network.apply({"params": {**frozen_actor, **critic}}, obs)

    @jax.jit
    def policy_kl(actor):
        new_policy, _ = network.apply({"params": {**actor, **critic}}, obs)
        return old_policy.kl_divergence(new_policy).mean()

    return policy_kl


def episode_returns(rollouts):
    return np.asarray(jnp.where(rollouts.valid, rollouts.reward, 0).sum(axis=0))


def mean_value_error(network, actor, critic, rollouts, targets, reward_scale):
    values = value_predictions(network, actor, critic, rollouts)
    errors = (values - targets).ravel()[valid_indices(rollouts)] * reward_scale
    return {
        "parameters": count_params(critic),
        "heldout_return_rmse": float(jnp.sqrt(jnp.square(errors).mean())),
        "heldout_return_bias": float(errors.mean()),
    }


def match_kl(frozen_actor, actor, measure_kl, target):
    def interpolate(scale):
        return jax.tree.map(lambda old, new: old + scale * (new - old), frozen_actor, actor)

    if target <= 1e-8:
        return frozen_actor, 0.0
    if float(measure_kl(actor)) <= target:
        return actor, 1.0
    low, high = 0.0, 1.0
    for _ in range(24):
        middle = (low + high) / 2.0
        if float(measure_kl(interpolate(middle))) < target:
            low = middle
        else:
            high = middle
    scale = (low + high) / 2.0
    return interpolate(scale), scale


def run_diagnostic(args):
    checkpoint = msgpack_restore(args.checkpoint.read_bytes())
    config = json.loads(checkpoint["config_json"])
    if config.get("CRITIC_LAYER_NORM"):
        raise ValueError("Use a symmetric PPO checkpoint trained without critic LayerNorm.")
    if config["ACTOR_HIDDEN_SIZES"] != config["CRITIC_HIDDEN_SIZES"]:
        raise ValueError("The frozen PPO checkpoint must use symmetric widths.")
    params = split_params(jax.tree.map(jnp.asarray, checkpoint["params"]))
    frozen_actor, original_critic = params["actor"], params["critic"]
    obs_stats = SimpleNamespace(**checkpoint["obs_stats"])
    reward_scale = np.sqrt(checkpoint["reward_var"] + 1e-8) if config["NORMALIZE_ENV"] else 1.0
    env = make_env(config)
    actor_sizes = tuple(config["ACTOR_HIDDEN_SIZES"])
    original_model = ActorCritic(env.action_dim, actor_sizes, actor_sizes)
    collect = make_collector(original_model, original_critic, env, obs_stats, args.horizon)
    fit_key, holdout_key, update_key, eval_key, init_key = jax.random.split(
        jax.random.key(config["SEED"]), 5
    )
    rng = np.random.default_rng(config["SEED"])
    fitting = collect(frozen_actor, fit_key, args.fit_episodes)
    holdout = collect(frozen_actor, holdout_key, args.holdout_episodes)
    policy_batch = collect(frozen_actor, update_key, args.update_episodes)
    gamma = config["GAMMA"]
    fit_indices = valid_indices(fitting)
    fit_obs, fit_returns = take_transitions(
        (fitting.obs, return_to_go(fitting, gamma, reward_scale)),
        fit_indices, fitting.reward.shape,
    )
    fitting_batches = rng.integers(len(fit_indices), size=(args.fit_steps, args.fit_batch_size))
    holdout_returns = return_to_go(holdout, gamma, reward_scale)
    models = {"original_critic": (original_model, original_critic)}
    for label, width in (("small_critic", args.small_width), ("large_critic", args.large_width)):
        model = ActorCritic(env.action_dim, actor_sizes, (width,) * len(actor_sizes))
        dummy = make_dummy_observation(env.obs_shape, config["NORMALIZE_ENV"])
        initial = split_params(model.init(init_key, dummy)["params"])["critic"]
        models[label] = model, fit_critic(
            model, frozen_actor, initial, fit_obs, fit_returns, fitting_batches, config
        )

    value_metrics = {}
    advantages = {"monte_carlo": return_to_go(policy_batch, gamma, reward_scale)}
    for label, (model, critic) in models.items():
        value_metrics[label] = mean_value_error(
            model, frozen_actor, critic, holdout, holdout_returns, reward_scale
        )
        values = value_predictions(model, frozen_actor, critic, policy_batch)
        advantages[label] = critic_advantages(values, policy_batch, config, reward_scale)

    indices = valid_indices(policy_batch)
    minibatches = min(config["NUM_MINIBATCHES"], len(indices))
    usable = len(indices) // minibatches * minibatches
    batches = np.concatenate([
        rng.permutation(indices)[:usable].reshape(minibatches, -1)
        for _ in range(config["NUM_EPOCHS"])
    ])
    update_actor = make_actor_updater(
        original_model, frozen_actor, original_critic, policy_batch, batches, config
    )
    candidates = {label: update_actor(adv) for label, adv in advantages.items()}
    kl_obs = take_transitions(policy_batch.obs, indices, policy_batch.reward.shape)
    measure_kl = make_policy_kl(original_model, frozen_actor, original_critic, kl_obs)
    raw_kl = {label: float(measure_kl(actor)) for label, actor in candidates.items()}
    unchanged_returns = episode_returns(collect(frozen_actor, eval_key, args.eval_episodes, True))

    def evaluate(actor):
        returns = episode_returns(collect(actor, eval_key, args.eval_episodes, True))
        changes = returns - unchanged_returns
        return {
            "mean_return": float(returns.mean()),
            "mean_paired_return_change": float(changes.mean()),
            "std_paired_return_change": float(changes.std()),
            "policy_kl": float(measure_kl(actor)),
        }

    matched_kl = max(0.0, min(raw_kl.values()))
    result = {
        "environment": config["ENV_NAME"],
        "seed": config["SEED"],
        "checkpoint": str(args.checkpoint),
        "checkpoint_train_steps": checkpoint["train_steps"],
        "settings": {key: value for key, value in vars(args).items() if not isinstance(value, Path)},
        "used_actor_transitions_per_epoch": usable,
        "unchanged_policy": {
            "mean_return": float(unchanged_returns.mean()),
            "mean_paired_return_change": 0.0,
            "policy_kl": 0.0,
        },
        "value_fit": value_metrics,
        "same_ppo_settings": {label: evaluate(actor) for label, actor in candidates.items()},
        "matched_kl_target": matched_kl,
        "matched_kl_informative": matched_kl > 1e-8,
        "matched_policy_change": {},
    }
    for label, actor in candidates.items():
        matched_actor, scale = match_kl(frozen_actor, actor, measure_kl, matched_kl)
        result["matched_policy_change"][label] = {**evaluate(matched_actor), "update_scale": scale}
    return result


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--small-width", type=positive_int, required=True)
    parser.add_argument("--large-width", type=positive_int, required=True)
    parser.add_argument("--fit-episodes", type=positive_int, default=128)
    parser.add_argument("--holdout-episodes", type=positive_int, default=32)
    parser.add_argument("--update-episodes", type=positive_int, default=32)
    parser.add_argument("--eval-episodes", type=positive_int, default=128)
    parser.add_argument("--horizon", type=positive_int, default=1000)
    parser.add_argument("--fit-steps", type=positive_int, default=512)
    parser.add_argument("--fit-batch-size", type=positive_int, default=256)
    args = parser.parse_args()
    if args.small_width >= args.large_width:
        parser.error("--small-width must be smaller than --large-width")
    result = run_diagnostic(args)
    report = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Saved diagnostic to {args.output}")


if __name__ == "__main__":
    main()
