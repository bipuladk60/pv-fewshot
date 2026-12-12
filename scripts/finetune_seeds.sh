#!/usr/bin/env bash
# Fine-tune a backbone with several seeds (run inside WSL from the project root).
# Usage: bash scripts/finetune_seeds.sh resnet18 "" 0 1 2
#        bash scripts/finetune_seeds.sh resnet18 --per-image-norm 0 1 2
set -euo pipefail
backbone=$1; flag=$2; shift 2
suffix=""; [ -n "$flag" ] && suffix="_pinorm"
for seed in "$@"; do
  log="results/metrics/finetune_${backbone}${suffix}_seed${seed}_log.txt"
  PYTHONUNBUFFERED=1 ~/venvs/pv-fewshot/bin/python -m src.finetune --backbone "$backbone" --seed "$seed" $flag > "$log" 2>&1
  echo "seed $seed done"
  grep -E -- "-> test" "$log"
done
