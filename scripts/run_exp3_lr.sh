#!/usr/bin/env bash
# Control for Experiment 3: in run_exp3.sh the ImageNet-only runs used lr 3e-4 while
# the PlantVillage-pretrained full fine-tuning runs used lr 1e-4. Here the
# PlantVillage starts are fine-tuned with lr 3e-4 too, so the comparison
# "PlantVillage pre-training vs ImageNet only" uses the same learning rate.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

for seed in 0 1 2; do
  for k in 5 10 20; do
    for init in baseline_color strong_aug; do
      $PY scripts/train.py --name fs_${init}_full-lr3e-4_k${k}_s$seed \
          --init outputs/runs/${init}_s$seed/model.pt --fewshot $k --seed $seed \
          --lr 3e-4 --epochs 30 --batch-size 32 --workers 8
    done
  done
done
$PY scripts/summarize_runs.py
