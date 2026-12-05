#!/usr/bin/env bash
# Experiment 1: baseline ResNet-18 on PlantVillage colour images, 3 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
for seed in 0 1 2; do
  $PY scripts/train.py --name baseline_color_s$seed --variant color --seed $seed \
      --epochs 3 --batch-size 64 --workers 8
  $PY scripts/evaluate.py --run baseline_color_s$seed --sets pv_color pv_segmented pv_grayscale plantdoc --workers 8
done
$PY scripts/summarize_runs.py
