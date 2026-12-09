#!/usr/bin/env bash
# Use the plain symmetric checkpoints produced by the LayerNorm sweep.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
unset LD_LIBRARY_PATH

read -r -a environments <<< "${ENVS:-hopper walker2d ant}"
read -r -a seeds <<< "${SEEDS:-0 1 2}"
output_dir="${EXPERIMENT_DIR:-outputs/ppo-critic-experiments}"

for environment in "${environments[@]}"; do
  for widths in "64 256 187" "128 512 373"; do
    read -r small large symmetric <<< "$widths"
    for seed in "${seeds[@]}"; do
      checkpoint="$output_dir/checkpoints/$environment/a${symmetric}_c${symmetric}_lnfalse/seed${seed}.msgpack"
      if [[ ! -f "$checkpoint" ]]; then
        printf 'Missing %s. Run ppo_critic_layer_norm.sh first.\n' "$checkpoint" >&2
        exit 1
      fi
      uv run python -m rl_starters.algorithms.brax.ppo_critic_diagnostic \
        --checkpoint "$checkpoint" --small-width "$small" --large-width "$large" \
        --output "$output_dir/diagnostic/$environment/a${symmetric}_seed${seed}.json" "$@" \
        "WANDB_GROUP=${WANDB_GROUP:-ppo-critic-diagnostic}" \

    done
  done
done
