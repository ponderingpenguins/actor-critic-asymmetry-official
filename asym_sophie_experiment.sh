#!/usr/bin/env bash
# Sweep different actor/critic asymmetries (hidden width, depth 2).
# Run names are auto-generated as ppo_<env>_a<actor>_c<critic>.
# One script per experiment; each experiment gets its own wandb group.

# Stop the whole sweep if any run fails (including Ctrl+C).
set -e
echo "Running Sophie's experiment"
GROUP="asym-width-hopper-v1"

# The system CUDA 12.2 in LD_LIBRARY_PATH shadows the newer CUDA libs bundled
# with jax[cuda] and breaks GPU init (cuSPARSE not found), so drop it.
unset LD_LIBRARY_PATH

# "actor_width critic_width"
SIZES=(64 128 256 512)
envs=(ant halfcheetah hopper humanoid inverted_pendulum reacher walker2d)

for env in "${envs[@]}"; do
    for actor in "${SIZES[@]}"; do
        for critic in "${SIZES[@]}"; do
            echo "I'm running"
            uv run python -m rl_starters.algorithms.brax.ppo_brax \
                "ENV_NAME=$env" \
                "ACTOR_HIDDEN_SIZES=[$actor,$actor]" \
                "CRITIC_HIDDEN_SIZES=[$critic,$critic]" \
                "WANDB_GROUP=asym-${env}"
        done
    done
done
