# Haukur's Labbook

[Notes index](./index.md)

## 01.12.2026: Setup and first look

This is a jax environment, runs pretty fast on cpu, no need to try to run on "mps"

Actor/critic sizes in ppo_brax are now set separately (ACTOR_HIDDEN_SIZES / CRITIC_HIDDEN_SIZES),
with separate grad clipping + Adam per network (optax.multi_transform).

TODO: VF_COEF scales the critic loss, and a bigger critic may want a different value.
Either keep VF_COEF fixed across a size sweep (and say so), or sweep it jointly with the sizes,
otherwise a size effect could really be a VF_COEF mismatch.


To set sizes from the command line:
```
uv run python -m rl_starters.algorithms.brax.ppo_brax 'ACTOR_uIDDEN_SIZES=[64,64]' 'CRITIC_HIDDEN_SIZES=[1024,1024]'
```

## 03.12.2026: Does actor/critic size asymmetry affect PPO performance? ((Brax)

QUESTION
Does the relative capacity of the actor and critic affect PPO on Brax, independent of total size?

HYPOTHESIS
H1: A critic larger than the actor helps, because value estimation is the harder regression problem
    and a better critic gives lower-variance advantages.
H0: Only total capacity or the width of the smaller network matters. Asymmetry itself has no effect.

- I think that symmetric actor-critics will work well (that's what we know from before). And I think that a smaller actor will also work well, but if it is too small it might overfit the critic (like we saw in the paper "optimistic critics can empover small actors"). I think that a larger actor will make the policy overfit, and the critic might underfit (not have the capacity). I also think there might be no sweet spot there, or advantage of a slightly larger actor and a smaller critic

METHOD
- Independent variable: (actor width, critic width), depth fixed at 2.
    actor > critic: 1024/64, 512/128
    actor = critic: 256/256   <- control
    critic > actor: 64/1024, 128/512
- Held fixed: everything else in configs/brax/ppo_brax.yaml (LR 3e-4, VF_COEF 0.5, ENT_COEF 0,
  CLIP_EPS 0.2, 5e7 timesteps), same env.
- Dependent variables: eval return (final and learning curve), plus critic value loss and grad norms.
- Seeds: only 1 seed, seed=0 for all runs. This is just for quick testing, but can't rule out random error.
- Script: actor-critic-assymetry/asym_width_hopper.sh, wandb project actor-critic-asymmetry, run names
  ppo_<env>_a<actor>_c<critic>.

CONTROLS AND CONFOUNDS
- VF_COEF kept fixed at 0.5, not swept. Reasoning: actor and critic are separate networks with separate
  Adam and grad clipping, and Adam is roughly invariant to loss scale, so VF_COEF should barely matter.
  The one exception is the critic grad norm exceeding MAX_GRAD_NORM. This comes from reading the code and
  has NOT been tested. Check the logged grad norms to confirm.
- Known confound: the critic may want a different LR from the actor at different sizes. Not controlled here.
  If results look size-dependent, this is the first thing to rule out.
- The 256/256 control has a different total parameter count from the asymmetric pairs, so "asymmetry"
  and "total capacity" are partly mixed up. A follow-up could match total parameters.

RESULTS
Env: hopper, 5e7 timesteps, 1 seed (SEED=0) per config. All 5 runs finished.
Eval return (TEST_NUM_ENVS=128, 21 eval points per run). "last5" = mean of last 5 evals, "mean" = mean over
the whole curve (a rough speed-of-learning measure).

| actor/critic | case             | final  | last5  | max    | mean   |
|--------------|------------------|--------|--------|--------|--------|
| 1024/64      | actor > critic   | 2343   | 2302   | 2366   | 1632   |
| 512/128      | actor > critic   | 2445   | 2374   | 2450   | 1914   |
| 256/256      | equal (control)  | 2361   | 2291   | 2368   | 1769   |
| 128/512      | critic > actor   | 1397   | 1393   | 1412   | 1370   |
| 64/1024      | critic > actor   | 2104   | 2306   | 2536   | 2121   |

Grad norms (MAX_GRAD_NORM = 0.5): critic grad norm max over training was 0.05-0.14 in every run, so the
critic was never clipped. Actor grad norm median was 1.4-7.1, i.e. the actor is always clipped.
Final value loss: 0.029 (1024/64), 0.009 (512/128), 0.034 (256/256), 0.004 (128/512), 0.017 (64/1024).

Observations (no interpretation yet):
- 4 of 5 configs end at about 2300-2450 final return, including the 256/256 control. The spread among them
  (~150) is probably within seed noise, but I only have 1 seed so I can't say.
- 128/512 is the clear outlier: ~1400 and flat (last5 1393, max 1412), roughly 900 below the control.
- 64/1024 reaches the highest max (2536) and learns fastest (highest curve mean, 2121), but its final eval
  (2104) is below its last5 (2306), so it is still noisy at the end.
- The critic is never clipped, so the VF_COEF/clipping concern from CONTROLS AND CONFOUNDS did not apply
  here: the critic gradients are well below 0.5.
- Actor grad norm is high (median 7.1) for the worst run (128/512) and lowest (1.4) for 64/1024. The
  sign of that relation is unexplained.

INTERPRETATION
Inconclusive. Neither H1 nor H0 is supported or ruled out.
- 4 of 5 configs end at about the same return, so asymmetry made no clear difference on hopper.
- The critic > actor runs disagree with each other (64/1024 best learner, 128/512 worst), which looks like
  seed noise, not an effect of critic size. 1 seed per config can't settle it.
- Hopper may be too easy (possible ceiling at ~2400), so it may not be able to tell the configs apart.
Would change my mind: consistent results over several seeds, or a harder env where capacity matters.

NEXT
- rerun with multiple seeds (at least 128/512 and 64/1024, ideally all)
- try a harder env than hopper
- possible follow-ups: critic-specific LR, matched total parameters
- DONE: checked critic grad norm vs MAX_GRAD_NORM (critic never clipped)
- wandb: group runs per sweep/experiment, not just by project. WANDB_GROUP is currently one fixed value
  ("actor-critic-asymmetry-official") for everything, so different sweeps get mixed together. Set a distinct
  WANDB_GROUP per sweep (e.g. in the experiment script) so seeds and configs from one experiment can be compared cleanly.

---
SETUP NOTES (engineering, not results)
- wandb run names were hardcoded to {ALG_NAME}_{ENV_NAME}. Now include sizes; override with RUN_NAME=...
- asym_width_hopper.sh uses `set -e` (stops the sweep on failure or Ctrl+C) and `unset LD_LIBRARY_PATH`.
- WSL gotcha: LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64 shadows jax[cuda]'s bundled CUDA libs
  ("Unable to load cuSPARSE ... Falling back to cpu"). The "kernel mode driver version X.Y.Z"
  errors are harmless WSL noise.
- wandb login: `uv run wandb login`, key from wandb.ai/authorize.

## 08.12.2026: Actor/critic size grid (Brax)

QUESTION
How does PPO performance change when actor and critic width are varied independently?

HYPOTHESIS
We did not make an explicit hypothesis for this run, so lets treat this as exploratory.

METHOD
- Independent variables: actor width and critic width in {64, 128, 256, 512}, depth 2; env.
- Envs planned: ant, halfcheetah, hopper, humanoid, inverted_pendulum, reacher, walker2d (112 runs).
- Held fixed: configs/brax/ppo_brax.yaml, 5e7 timesteps.
- Dependent variable: eval return, "last5" = mean of last 5 evals.
- Seeds: 1 (SEED=0).
- Scripts: Sophie's actor-critic-assymetry/asym_sophie_experiment.sh, then asym_sophie_experiment_resume.sh
  for the rest. wandb group sophie-size-grid-v1.

RESULTS
Finished: ant 16/16, halfcheetah 16/16, hopper 11/16 (crashed at a256/c512).

ant, last5 (rows actor, columns critic)

| a \ c | 64   | 128  | 256  | 512  |
|-------|------|------|------|------|
| 64    | 6206 | 6639 | 6627 | 6402 |
| 128   | 7322 | 8211 | 8141 | 7053 |
| 256   | 7124 | 7196 | 7268 | 6166 |
| 512   | 7291 | 7676 | 8036 | 6439 |

halfcheetah, last5

| a \ c | 64   | 128  | 256  | 512  |
|-------|------|------|------|------|
| 64    | 4499 | 4898 | 5315 | 5319 |
| 128   | 4984 | 4855 | 4925 | 5493 |
| 256   | 5424 | 5119 | 4756 | 4950 |
| 512   | 5064 | 5455 | 5429 | 5429 |

- Larger actor beats the mirrored larger-critic pair: ant 5/6, halfcheetah 4/6 (whole-curve mean: 5/6, 3/6).
- ant: actor 64 has the lowest row average, critic 512 the lowest column average.
- hopper a128/c512: 2533 here vs 1393 in the 03.12 sweep, both SEED=0.

Heatmaps: ![ant and halfcheetah](./figures/size_grid_heatmaps.png)

EVALUATION (ant, halfcheetah)

|                                  | ant       | halfcheetah |
|----------------------------------|-----------|-------------|
| range across 16 configs          | 6166-8211 | 4499-5493   |
| best (actor/critic)              | 128/128   | 128/512     |
| worst (actor/critic)             | 256/512   | 64/64       |
| larger actor wins mirrored pair  | 5/6       | 4/6         |
| mean advantage of larger actor   | ~+600     | ~+100       |

- Mirrored pairs (e.g. 64/512 vs 512/64) have nearly the same total parameter count, so they compare
  where the capacity goes. Comparisons with symmetric configs still mix in total size.
- ant: actor 64 has the weakest row average (~6470), critic 512 the weakest column average (~6520).
- halfcheetah: differences are small. Actor 512 and critic 512 have the highest row/column averages,
  possibly a mild benefit from more capacity.
- The envs disagree about critic 512 (worst on ant, best on halfcheetah).
- "last5" is used because a single final eval can be noisy. It measures end performance, not speed of learning.

INTERPRETATION
Inconclusive. No clear advantage for small actor / large critic; ant leans slightly towards larger actors,
halfcheetah is close to a toss-up. The evidence is weak: one seed, 5/6 could plausibly happen by chance,
and the hopper repeat shows that a single run can differ by over 1000 return.
This does not refute the claim from the literature: this is PPO, one seed, and a 64-wide actor may not be
small enough to show the effect.

NEXT
- run the remaining 69 configs (resume script)
- multiple seeds, starting with ant
- run each env entirely on one machine, so hardware is not mixed into size comparisons

OPEN QUESTION
Why does hopper a128/c512 differ between sweeps with the same seed (final 1397 vs 2504)?
- Leading explanation (untested): different GPUs, RTX 3070 under WSL (03.12) vs A100 (08.12).
- JAX/Brax/MuJoCo/Flax versions match. Recorded commits differ only in the wandb ENTITY setting.
  Python differs slightly (3.12.13 vs 3.12.15).
- a256/c256 matched closely across the same two machines (2361 vs 2364).
- Test: run a128/c512 twice on each machine. Repeats that agree within a machine but not between them
  point to hardware; repeats that differ on one machine mean the runs are nondeterministic anyway.

## 09.12.2026: Table I of "Honey, I Shrunk The Actor", PPO rows only

QUESTION
In the paper's Table I, how far could they shrink the PPO actor without losing performance?

METHOD
- Source: Table I of Mysore et al. (2021), PPO rows only (8 tasks). Numbers copied by hand from the paper, not rerun.
- Each task reports up to 3 configs: baseline, symmetric actor, asymmetric actor (small actor, larger critic).
  Sizes are read as two-layer widths |w, w|. The asymmetric critic is the size listed in the table.
- Plot: actor width (rows) x critic width (columns), colour and number = mean reward ± std. Only reported configs are filled.
  Colour scales differ per panel.
- Script: haukurs_notes/scripts/plot_table1_ppo_heatmap.py

RESULTS
![PPO Table I heatmaps](./figures/table1_ppo_heatmaps.png)

Actor size reduction of the asymmetric actor (relative to the symmetric actor), PPO:
Pong 98.62%, Acrobot 90.33%, Reacher 90.15%, Food Collector 87.82%, Pixelcopter 71.30%,
HalfCheetah 68.01%, Pendulum 0%, Ant 0%. Mean over all 8 tasks ~63%, over the 6 tasks with a reduction ~84%.

Conclusion (PPO only):
For PPO, they could shrink the actor by 68-99% in 6 of the 8 tasks while staying close to the symmetric
actor's reward. The actor was already reduced by symmetric tuning in Acrobot, Ant and Pendulum. PPO got no further
reduction on Pendulum or Ant, where the asymmetric actor equals the symmetric one (0%).
The paper's 77% average is across algorithms, so it does not apply to PPO alone.

CAVEATS
- On Pixelcopter (19.91 vs threshold 20) and Food Collector (48.05 vs 50) the asymmetric PPO actor ends just below
  the paper's success threshold. Both gaps are well inside the reported std. The other 4 reduced tasks meet their thresholds.
- I read "reduction" as relative to the symmetric actor (Ant and Pendulum show 0% where both are the same size).
  The table does not state this.
- Table I reports mean ± std only. Seed count not checked here.
- Averages are unweighted means of the reported percentages.

## 09.12.2026: Keep total parameters fixed when comparing actor/critic sizes

NOTE
We should keep the total number of parameters (actor + critic) the same across configs.
Currently we can only fairly compare mirror cases (e.g. a128/c512 vs a512/c128), since those have the same total.
We would like to compare actor < critic, actor = critic and actor > critic at a fixed total parameter budget.

TODO
- Pick a total parameter budget and find actor/critic widths (or depths) that hit it for each of the three cases.
- Widths will not match the budget exactly, so report the actual parameter count per config.
