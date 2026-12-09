#!/usr/bin/env bash
# Swapped widths and symmetric controls, paired by environment and seed.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
unset LD_LIBRARY_PATH

read -r -a environments <<< "${ENVS:-hopper walker2d ant}"
read -r -a seeds <<< "${SEEDS:-0 1 2}"
output_dir="${EXPERIMENT_DIR:-outputs/ppo-critic-experiments}"

for environment in "${environments[@]}"; do
  for widths in "64 256" "256 64" "187 187" "128 512" "512 128" "373 373"; do
    read -r actor critic <<< "$widths"
    for seed in "${seeds[@]}"; do
      for norm in false true; do
        if [[ "${CHECKPOINTS_ONLY:-0}" == 1 && ( "$actor" != "$critic" || "$norm" == true ) ]]; then
          continue
        fi
        checkpoint_dir=""
        if [[ "$actor" == "$critic" && "$norm" == false ]]; then
          checkpoint_dir="$output_dir/checkpoints/$environment/a${actor}_c${critic}_ln${norm}"
        fi
        name="ppo_${environment}_a${actor}_c${critic}_ln${norm}_seed${seed}"
        uv run python -m rl_starters.algorithms.brax.ppo_brax \
          "ENV_NAME=$environment" "NUM_SEEDS=1" "SEED=$seed" \
          "ACTOR_HIDDEN_SIZES=[$actor,$actor]" "CRITIC_HIDDEN_SIZES=[$critic,$critic]" \
          "CRITIC_LAYER_NORM=$norm" "TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-50000000}" \
          "WANDB_GROUP=${WANDB_GROUP:-ppo-critic-layer-norm}" \
          "WANDB_MODE=${WANDB_MODE:-online}" "RUN_NAME=$name" \
          "CHECKPOINT_DIR=$checkpoint_dir" "hydra.run.dir=$output_dir/training/$name" "$@"
      done
    done
  done
done
