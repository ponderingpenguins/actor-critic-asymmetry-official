"""Save the policy and normalization statistics used by the critic diagnostic."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
from flax.serialization import msgpack_serialize


def save_policy_checkpoint(config, seed, train_state, obs_norm_state, reward_var):
    obs_stats = {}
    if obs_norm_state is not None:
        obs_stats = {
            name: getattr(obs_norm_state, name)
            for name in ("actor_mean", "actor_var", "critic_mean", "critic_var")
        }
    directory = Path(config["CHECKPOINT_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"seed{seed}.msgpack"
    payload = msgpack_serialize({
        "config_json": json.dumps({**config, "SEED": seed}),
        "params": jax.device_get(train_state.params),
        "obs_stats": jax.device_get(obs_stats),
        "reward_var": float(reward_var),
        "train_steps": int(train_state.timesteps),
    })
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(payload)
        except OSError:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"[Seed {seed}] Saved policy checkpoint to {path}")
