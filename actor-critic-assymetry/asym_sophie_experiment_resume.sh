#!/usr/bin/env bash
# Resume Sophie's actor/critic size grid (see asym_sophie_experiment.sh).
# Already finished on wandb: ant (16/16), halfcheetah (16/16), hopper (11/16).
# It crashed during hopper a256 c512, so that run is repeated.
# All runs go into one wandb group; group by ENV_NAME in the UI to split by env.
#
# DRY_RUN=1 bash <this script>   prints the remaining runs without starting them.

# Stop the whole sweep if any run fails (including Ctrl+C).
set -e

GROUP="sophie-size-grid-v1"

# See asym_width_hopper.sh: system CUDA libs break jax[cuda] GPU init.
unset LD_LIBRARY_PATH

SIZES=(64 128 256 512)
envs=(hopper humanoid inverted_pendulum reacher walker2d)

for env in "${envs[@]}"; do
    for actor in "${SIZES[@]}"; do
        for critic in "${SIZES[@]}"; do
            # Skip the hopper runs that already finished.
            if [[ $env == hopper ]] && { (( actor < 256 )) || (( actor == 256 && critic < 512 )); }; then
                continue
            fi

            echo "Running $env actor=$actor critic=$critic"
            [[ -n "${DRY_RUN:-}" ]] && continue

            uv run python -m rl_starters.algorithms.brax.ppo_brax \
                "ENV_NAME=$env" \
                "ACTOR_HIDDEN_SIZES=[$actor,$actor]" \
                "CRITIC_HIDDEN_SIZES=[$critic,$critic]" \
                "WANDB_GROUP=$GROUP"
        done
    done
done
