## 08.12.2026 — Does critic LayerNorm help PPO use a larger critic?

QUESTION

When actor and critic widths are swapped, does critic-only LayerNorm improve the small-actor/large-critic pairing more than the large-actor/small-critic pairing? How do both compare with a symmetric policy and critic at a similar parameter budget?

Simply put, it is an investigation of regularization on the actor-critic asymmetry. Inspired by the BRO paper's regularization approach.

HYPOTHESIS

- **H1.** LayerNorm improves the small-actor/large-critic pairing more than the reversed pairing. Its return stays close to or exceeds the symmetric baseline at the same capacity budget.
- **H0.** LayerNorm does not consistently change the return gap between the swapped configurations across paired seeds.

METHOD

- **Environments.** Run Brax PPO on `hopper`, `walker2d`, and `ant`. Compare returns within each task.
- **Architectures.** At the lower capacity budget, compare actor/critic widths `64/256`, `256/64`, and `187/187`. At the higher budget, compare `128/512`, `512/128`, and `373/373`. Each network has two hidden layers of the listed width. The symmetric baselines approximately match their pairs' parameter budgets. Record the actor and critic parameter counts reported by the trainer.
- **Intervention and baselines.** Run each architecture with critic LayerNorm off and on. Apply LayerNorm after each critic hidden dense layer, before the existing tanh. The LayerNorm-off runs are the plain PPO controls. Keep the actor architecture, activations, observation and reward normalization, optimizer, and rollout settings fixed across each comparison.
- **Budget and seeds.** Use a 50-million-environment-step budget per run. Use seeds `0`, `1`, and `2` in every condition for 108 planned training runs.
- **Measurements.** Compare mean return over the last five evaluations and mean return across the learning curve. Within each task, budget, and seed, calculate the small-actor/large-critic minus large-actor/small-critic return gap. Compare that gap with LayerNorm off and on, and compare each pairing with its symmetric baseline. Inspect critic value loss and gradient norms as secondary diagnostics.
- **Reproduction.** Run `bash actor-critic-assymetry/ppo_critic_layer_norm.sh` from the repo root. W&B project `actor-critic-asymmetry`, group `ppo-critic-layer-norm`. The launcher saves the 18 plain symmetric PPO checkpoints for the shared-data diagnostic.

CONTROLS AND CONFOUNDS

RESULTS

INTERPRETATION

NEXT

SETUP NOTES (engineering, not results)

---

## 08.12.2026 — Do larger PPO critics give the same actor better updates?

QUESTION

When a small and a large critic are fit on the same trajectories from a frozen PPO actor, which predicts held-out returns better? Does the better-fitting critic produce a larger improvement in evaluation return after updating a copy of that actor?

Inspired by the BRO paper's observation on critic evaluation.

HYPOTHESIS

- **H1.** The larger critic has lower held-out return error and gives the frozen actor a better update. The return advantage is visible under the same PPO settings and when the two policies change by the same amount.
- **H0.** The larger critic does not consistently improve held-out value predictions or the actor's return after an update across paired seeds.

METHOD

- **Frozen policies.** Use the 18 LayerNorm-off symmetric PPO checkpoints from Hopper, Walker2d, and Ant. For each task and seed, the `187/187` checkpoint anchors the critic-width comparison `64` versus `256`, and the `373/373` checkpoint anchors `128` versus `512`. Each critic has two hidden layers. All diagnostic critics use plain PPO architectures.
- **Shared data.** For each checkpoint, collect 128 episodes for critic fitting, 32 for held-out value scoring, and 32 for the actor update. Collect all three sets with the same frozen policy and checkpoint normalization statistics. The small and large critics receive the same fit trajectories, discounted Monte Carlo return targets, and 512 minibatch updates of 256 samples each.
- **Baselines.** Evaluate the unchanged frozen policy. From copies of that policy, run PPO updates using advantages from the small critic, large critic, and the checkpoint's original PPO critic. Also run a reference update that uses discounted Monte Carlo returns directly.
- **Update comparisons.** First compare candidates after one full PPO update using the same optimizer settings and shared minibatches. Then scale each actor's parameter change down to match the smallest mean policy KL observed across those updates. This compares the directions at approximately equal amounts of policy change.
- **Measurements.** Measure held-out value RMSE and signed error against discounted returns. Evaluate the unchanged actor and all updated actors on the same seeds for 128 fresh episodes per checkpoint. Record policy KL and the mean paired change in return from the unchanged actor.
- **Reproduction.** Run `bash actor-critic-assymetry/ppo_critic_diagnostic.sh` after the symmetric PPO checkpoints are available. To prepare just those checkpoints, run `CHECKPOINTS_ONLY=1 bash actor-critic-assymetry/ppo_critic_layer_norm.sh`. Reports go to `outputs/ppo-critic-experiments/diagnostic/` as one JSON file per checkpoint.

CONTROLS AND CONFOUNDS

RESULTS

INTERPRETATION

NEXT

SETUP NOTES (engineering, not results)
