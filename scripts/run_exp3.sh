#!/usr/bin/env bash
# Experiment 3: how much do a few labelled field images help?
#   start point : baseline_color_s<seed> or strong_aug_s<seed> (trained on PlantVillage),
#                 or plain ImageNet weights (control: no PlantVillage at all)
#   k           : 5 / 10 / 20 PlantDoc images per class (drawn with the same seed)
#   fine-tuning : "head" = only the last layer (lr 1e-3), "full" = all layers (lr 1e-4)
# Every run is tested on the same held-out PlantDoc test set (2024 images).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
EPOCHS=30

ft() {  # ft <name> <args...>
  $PY scripts/train.py --name "$1" --epochs $EPOCHS --batch-size 32 --workers 8 "${@:2}"
}

for seed in 0 1 2; do
  for k in 5 10 20; do
    for init in baseline_color strong_aug; do
      ckpt=outputs/runs/${init}_s$seed/model.pt
      ft fs_${init}_head_k${k}_s$seed --init $ckpt --fewshot $k --seed $seed --freeze-backbone --lr 1e-3
      ft fs_${init}_full_k${k}_s$seed --init $ckpt --fewshot $k --seed $seed --lr 1e-4
    done
    ft fs_imagenet_full_k${k}_s$seed --fewshot $k --seed $seed --lr 3e-4
  done
done
$PY scripts/summarize_runs.py
