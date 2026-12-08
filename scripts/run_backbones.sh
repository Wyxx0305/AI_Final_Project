#!/usr/bin/env bash
# Larger / differently pre-trained backbones, same protocol as the ResNet-18 runs.
#
#   1. Experiment 1: train on PlantVillage colour images (3 epochs, AdamW, batch 64,
#      basic augmentation). The learning rate is chosen from {3e-4, 1e-4} on PlantVillage
#      *validation* accuracy with seed 0 (ties keep 3e-4, the ResNet-18 value); seeds 1
#      and 2 then use the chosen rate. The field test set plays no part in the choice.
#   2. Experiment 3: whole photo vs leaf crops for the PlantVillage-trained models.
#   3. Experiment 4: few-shot from the backbone's own pre-trained weights (no PlantVillage),
#      k = 5 / 10 / 20 field images per class, 30 epochs, batch 32:
#        all layers   lr 3e-4 for CNNs, 1e-4 for ViTs (fixed in advance, not tuned)
#        linear probe last layer only, frozen backbone kept in eval mode, lr 1e-3
#
# Finished runs (summary.json present) are skipped, so the script can be restarted.
#   bash scripts/run_backbones.sh                 # all five backbones
#   ARCHS="resnet50" bash scripts/run_backbones.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
ARCHS=${ARCHS:-"resnet50 convnext_tiny vit_b_16 dinov2_vitb14 clip_vitb16"}
W=${WORKERS:-16}

run() {  # run <name> <args...>: train unless already finished
  if [ -f "outputs/runs/$1/summary.json" ]; then echo "skip $1"; return; fi
  $PY scripts/train.py --name "$1" --workers $W "${@:2}"
}

best_val() {  # best PlantVillage validation accuracy of a run
  $PY -c "import json,sys; print(max(h['val_acc'] for h in json.load(open(sys.argv[1]))))" \
      "outputs/runs/$1/history.json"
}

if [ ! -d data/PlantDoc-crops ]; then
  $PY scripts/leaf_crops.py prepare
fi

pv_runs=()
for arch in $ARCHS; do
  # 1. PlantVillage training, learning rate chosen on validation accuracy (seed 0).
  for lr in 3e-4 1e-4; do
    run bb_${arch}_lr${lr}_s0 --arch $arch --variant color --lr $lr --seed 0
  done
  a=$(best_val bb_${arch}_lr3e-4_s0); b=$(best_val bb_${arch}_lr1e-4_s0)
  lr=$($PY -c "print('1e-4' if $b > $a else '3e-4')")
  echo "$arch: val acc lr3e-4=$a lr1e-4=$b -> lr $lr" | tee -a outputs/backbones_lr_choice.txt
  for seed in 1 2; do
    run bb_${arch}_lr${lr}_s$seed --arch $arch --variant color --lr $lr --seed $seed
  done
  for seed in 0 1 2; do pv_runs+=("bb_${arch}_lr${lr}_s$seed"); done

  # 3. Few-shot from the pre-trained weights.
  case $arch in resnet50|convnext_tiny) ft_lr=3e-4 ;; *) ft_lr=1e-4 ;; esac
  for seed in 0 1 2; do
    for k in 5 10 20; do
      run fs_${arch}_pre_full_k${k}_s$seed --arch $arch --fewshot $k --seed $seed \
          --lr $ft_lr --epochs 30 --batch-size 32
      run fs_${arch}_pre_headbn_k${k}_s$seed --arch $arch --fewshot $k --seed $seed \
          --freeze-backbone --bn-eval --lr 1e-3 --epochs 30 --batch-size 32
    done
  done
done

# 2. Leaf crops for the PlantVillage-trained models (own summary file, so the
#    ResNet-18 leaf_crops_summary.json is left as it is).
$PY scripts/leaf_crops.py evaluate --runs "${pv_runs[@]}" --summary leaf_crops_summary_backbones.json
echo "ALL_DONE"
