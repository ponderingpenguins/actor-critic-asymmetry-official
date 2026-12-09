"""Heatmaps of Table I (Mysore et al., "Honey, I Shrunk The Actor"), PPO rows only.

Axes: actor width (rows) x critic width (cols). Colour/number: reward.
Only configs reported in the paper are filled; other cells are blank.
Values are hand-copied from Table I: (actor, critic, reward, label).
"""
import numpy as np
import matplotlib.pyplot as plt

# env: list of (actor_w, critic_w, mean_reward, std)
PPO = {
    "Pendulum-v0": [(64, 64, -668.60, 551.85), (128, 128, -193.55, 40.14)],
    "Reacher-v2": [(64, 64, -4.37, 1.74), (16, 64, -5.49, 1.00)],
    "HalfCheetah-v2": [(64, 64, 3395, 1156.30), (32, 64, 3089, 919.25)],
    "Ant-v2": [(64, 64, 3734.58, 988.29), (8, 8, 3723.57, 760.94)],
    "Acrobot-v1": [(64, 64, -74.7, 0.30), (8, 8, -70.75, 0.33), (1, 8, -71.75, 0.50)],
    "Pong": [(64, 64, 0.85, 0.13), (4, 64, 0.83, 0.09)],
    "Pixelcopter": [(64, 64, 22.24, 9.86), (32, 64, 19.91, 10.03)],
    "Food Collector": [(128, 128, 50.25, 2.01), (32, 128, 48.05, 3.12)],
}

fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("#e6e6e6")

for ax, (env, cfgs) in zip(axes.flat, PPO.items()):
    sizes = sorted({c[0] for c in cfgs} | {c[1] for c in cfgs})
    idx = {s: i for i, s in enumerate(sizes)}
    grid = np.full((len(sizes), len(sizes)), np.nan)
    for a, c, r, _ in cfgs:
        grid[idx[a], idx[c]] = r
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, aspect="equal")
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    for a, c, r, sd in cfgs:
        frac = 0.5 if hi == lo else (r - lo) / (hi - lo)
        col = "black" if frac > 0.6 else "white"
        f = (lambda v: f"{v:.2f}") if max(abs(r), sd) < 100 else (lambda v: f"{v:.0f}")
        ax.text(idx[c], idx[a], f"{f(r)}\n± {f(sd)}", ha="center", va="center",
                color=col, fontsize=10)
    ax.set_xticks(range(len(sizes)), sizes)
    ax.set_yticks(range(len(sizes)), sizes)
    ax.set_xlabel("Critic width")
    ax.set_ylabel("Actor width")
    ax.set_title(env)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Reward")

fig.suptitle("PPO, Table I of 'Honey, I Shrunk The Actor' (mean ± std; "
             "blank = not reported; colour scales differ)", fontsize=13)
fig.tight_layout()
out = "haukurs_notes/figures/table1_ppo_heatmaps.png"
fig.savefig(out, dpi=150)
print(out)
