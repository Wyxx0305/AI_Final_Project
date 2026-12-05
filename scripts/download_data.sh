#!/usr/bin/env bash
# Download both datasets into data/ (about 3 GB in total).
#   PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset (raw/color, raw/grayscale, raw/segmented)
#   PlantDoc:     https://github.com/pratikkayal/PlantDoc-Dataset   (train/, test/)
set -euo pipefail
cd "$(dirname "$0")/../data"

if [ ! -d PlantVillage-Dataset ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git
  git -C PlantVillage-Dataset sparse-checkout set raw/color raw/grayscale raw/segmented
fi

if [ ! -d PlantDoc-Dataset ]; then
  git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git
fi

echo "PlantVillage color images: $(find PlantVillage-Dataset/raw/color -type f | wc -l)"
echo "PlantDoc images:           $(find PlantDoc-Dataset/train PlantDoc-Dataset/test -type f | wc -l)"
