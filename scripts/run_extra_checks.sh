#!/usr/bin/env bash
# Extra controls added after review:
#   1. grayscale-trained models tested on grayscale field photos (eval only)
#   2. PlantVillage split by physical leaf instead of by image, baseline retrained
#   3. last-layer fine-tuning with BatchNorm statistics fixed (true linear probe),
#      from the PV baseline and from ImageNet, plus ImageNet last layer with BN adapting
#   4. leaf crops re-evaluated with photo-level statistics
#   5. Grad-CAM for all seeds, with a centre-blob control
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

ft() {  # ft <name> <args...>
  $PY scripts/train.py --name "$1" --epochs 30 --batch-size 32 --workers 8 "${@:2}"
}

# 1
for seed in 0 1 2; do
  for run in grayscale_s$seed baseline_color_s$seed; do
    $PY scripts/evaluate.py --run $run --sets plantdoc plantdoc_gray --workers 8
  done
done

# 2
$PY scripts/prepare_leaf_split.py
for seed in 0 1 2; do
  $PY scripts/train.py --name baseline_color_leafsplit_s$seed --variant color --pv-split leaf \
      --seed $seed --epochs 3 --batch-size 64 --workers 8
done

# 3
for seed in 0 1 2; do
  for k in 5 10 20; do
    ft fs_baseline_color_headbn_k${k}_s$seed --init outputs/runs/baseline_color_s$seed/model.pt \
        --fewshot $k --seed $seed --freeze-backbone --bn-eval --lr 1e-3
    ft fs_imagenet_headbn_k${k}_s$seed --fewshot $k --seed $seed --freeze-backbone --bn-eval --lr 1e-3
    ft fs_imagenet_head_k${k}_s$seed --fewshot $k --seed $seed --freeze-backbone --lr 1e-3
  done
done

# 4
runs=""
for seed in 0 1 2; do
  runs="$runs baseline_color_s$seed segmented_s$seed strong_aug_s$seed"
  runs="$runs fs_baseline_color_full-lr3e-4_k20_s$seed fs_imagenet_full_k20_s$seed"
done
$PY scripts/leaf_crops.py evaluate --runs $runs

# 5
for seed in 0 1 2; do
  for run in baseline_color segmented grayscale strong_aug; do
    $PY scripts/gradcam.py --run ${run}_s$seed
  done
done

$PY scripts/summarize_runs.py
