#!/usr/bin/env bash
# Experiment 2: what does the model rely on, and does augmentation help?
#   - train on segmented leaves (no background)   -> background cue removed
#   - train on grayscale images                    -> colour cue removed
#   - train on colour images with strong augmentation (crop/light/blur/rotation)
# 3 seeds each; every model is also evaluated on all PlantVillage versions and PlantDoc.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SETS="pv_color pv_segmented pv_grayscale plantdoc"

run() {  # run <name> <extra train args...>
  local name=$1; shift
  $PY scripts/train.py --name "$name" --epochs 3 --batch-size 64 --workers 8 "$@"
  $PY scripts/evaluate.py --run "$name" --sets $SETS --workers 8
}

for seed in 0 1 2; do
  run segmented_s$seed  --variant segmented --seed $seed
  run grayscale_s$seed  --variant grayscale --seed $seed
  run strong_aug_s$seed --variant color --aug strong --seed $seed
done
$PY scripts/summarize_runs.py
