#!/usr/bin/env bash
# Frozen backbone on PlantVillage: is the field gap in the pre-trained features, or
# does full fine-tuning on lab images distort them?
#   Train only the new last layer on PlantVillage colour images (3 epochs, batch 64,
#   lr 1e-3 as in the few-shot linear probes); the backbone stays frozen and in eval
#   mode (--freeze-backbone --bn-eval). Compare with the fully fine-tuned runs of
#   run_backbones.sh (ResNet-18: baseline_color).
# Waits for run_backbones.sh to finish so the two do not share the GPU.
#   bash scripts/run_backbones_probe.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
ARCHS=${ARCHS:-"resnet18 resnet50 convnext_tiny vit_b_16 dinov2_vitb14 clip_vitb16"}
W=${WORKERS:-16}

while pgrep -f 'run_backbones\.sh' > /dev/null; do sleep 60; done

runs=()
for arch in $ARCHS; do
  for seed in 0 1 2; do
    name=pvprobe_${arch}_s$seed
    if [ -f "outputs/runs/$name/summary.json" ]; then
      echo "skip $name"
    else
      $PY scripts/train.py --name $name --arch $arch --variant color --seed $seed \
          --freeze-backbone --bn-eval --lr 1e-3 --workers $W
    fi
    runs+=("$name")
  done
done

$PY scripts/leaf_crops.py evaluate --runs "${runs[@]}" --summary leaf_crops_summary_pvprobe.json
echo "PROBE_DONE"
