#!/usr/bin/env bash
# Fine-tune a backbone with several seeds (run inside WSL from the project root).
# Usage: bash scripts/finetune_seeds.sh resnet18 1 2
set -euo pipefail
backbone=$1; shift
for seed in "$@"; do
  PYTHONUNBUFFERED=1 ~/venvs/pv-fewshot/bin/python -m src.finetune --backbone "$backbone" --seed "$seed" \
    > "results/metrics/finetune_${backbone}_seed${seed}_log.txt" 2>&1
  echo "seed $seed done"
  grep -E -- "-> test" "results/metrics/finetune_${backbone}_seed${seed}_log.txt"
done
