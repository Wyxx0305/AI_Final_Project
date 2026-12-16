# From Lab to Field: Diagnosing and Reducing Domain Shift in Plant Disease Classification

A model trained on PlantVillage (single leaves, plain background, controlled light)
is tested on PlantDoc (real field photos). We measure how much accuracy is lost,
find out why, and compare cheap ways to recover it. The main experiments use
ResNet-18; Experiment 5 repeats them with five larger or differently pre-trained
backbones.

![example images from both datasets](outputs/figures/fig0_datasets.png)

## Results at a glance

All numbers are field (PlantDoc) accuracy, mean ± std over 3 seeds, 27 shared
classes, 2,024 test photos. Experiments 1–4 use ResNet-18. Full tables:
[outputs/figures/tables.md](outputs/figures/tables.md) and
[outputs/backbones.md](outputs/backbones.md).

**1. The gap.** 99.6% on lab test images, 18.5% on field photos (chance: 3.7%).

![lab vs field](outputs/figures/fig1_gap.png)

**2. Lab-side fixes barely help.** Training without background (19.4%), without
color (7.8%) or with strong augmentation (19.8%) leaves the field gap almost
unchanged, even though strong augmentation makes the model robust to grayscale
images (52% -> 91%).

![train vs test condition](outputs/figures/fig2_cross_test.png)

**3. Framing is a partial cause.** On the same photos, cutting out single leaves
raises the baseline from 18.6% to 24.9% (every photo counted once), but most of
the gap remains: field leaves themselves look different. With framing matched,
strong augmentation does help (30.3%, 32.3% when all leaf crops of a photo are
averaged).

![whole photo vs leaf crops](outputs/figures/fig4_leaf_crops.png)

**4. A few real field images help most.** 5 labeled field images per class give
35–38%, 20 give 51–53% (all layers fine-tuned). PlantVillage pre-training beats
ImageNet-only only at 5 images per class; at 20 ImageNet is slightly better, and
with the backbone frozen (linear probe) ImageNet features are clearly better.

![few-shot fine-tuning](outputs/figures/fig3_fewshot.png)

**5. Larger backbones.** Fully fine-tuned on PlantVillage, no backbone gets past
26.4% in the field. Keeping the pre-trained backbone frozen and training only the
last layer on PlantVillage works much better for the models pre-trained on large
web data, and DINOv2 reaches 50.5% without any field image. With 20 field images
per class, the DINOv2 linear probe gives the best result overall (67.8%).

| Backbone | Pre-training | PV, all layers | PV, frozen | k=20, all layers | k=20, linear probe |
|---|---|---|---|---|---|
| ResNet-18 | ImageNet-1k | 18.5 | 16.6 | 52.9 | 46.5 |
| ResNet-50 | ImageNet-1k | 23.9 | 23.7 | 56.9 | 48.7 |
| ConvNeXt-T | ImageNet-1k | 26.4 | 31.1 | 64.0 | 56.9 |
| ViT-B/16 | ImageNet-1k | 17.9 | 27.8 | 59.6 | 50.1 |
| CLIP ViT-B/16 | 400M image-text pairs | 19.4 | 35.6 | 58.8 | 59.7 |
| DINOv2 ViT-B/14 | 142M images, no labels | 21.7 | 50.5 | 63.6 | 67.8 |

"PV" = trained on PlantVillage only; "k=20" = 20 field images per class, starting
from the pre-trained weights. The PlantVillage learning rate of each new backbone
was picked on PlantVillage validation accuracy
([outputs/backbones_lr_choice.txt](outputs/backbones_lr_choice.txt)).

**Checks.** Few-shot images and test images never overlap; a perceptual-hash
search found 20 near-duplicate test images, and dropping them changes no result
by more than 0.13 points. The PlantVillage vs ImageNet comparison uses the same
learning rate (`run_exp3_lr.sh`).

**Extra checks** (`run_extra_checks.sh`, `paired_stats.py`):
- PlantVillage split by physical leaf (`prepare_leaf_split.py`): lab 99.4%, field 17.4%, so
  the image-level split does not explain the gap.
- Grayscale model on grayscale field photos: 14.1% (7.8% on color photos).
- Last layer only with BatchNorm statistics fixed (`--bn-eval`), from PlantVillage and ImageNet.
- Grad-CAM for all seeds, with a center-blob control (`centre_prior_on_leaf_share`).
- Paired bootstrap intervals, per-class and species-only accuracy: [outputs/paired_stats.md](outputs/paired_stats.md).

**Where to find more**
- Grad-CAM heatmaps: `outputs/runs/<run>/gradcam/` (e.g. [baseline, field photos](outputs/runs/baseline_color_s0/gradcam/plantdoc_examples.png))
- Confusion matrices: `outputs/runs/<run>/confusion_*.png` (e.g. [baseline on PlantDoc](outputs/runs/baseline_color_s0/confusion_plantdoc.png))
- Every run's numbers: [outputs/results.csv](outputs/results.csv), `outputs/runs/<run>/summary.json`
- Near-duplicate examples: [outputs/figures/near_duplicate_pairs.png](outputs/figures/near_duplicate_pairs.png)

## Project layout

```
plantshift/            shared code
  classes.py           PlantDoc -> PlantVillage class mapping (27 shared classes)
  data.py              datasets, transforms (basic / strong augmentation)
  model.py             ResNet-18/50, ConvNeXt-T, ViT-B/16 (torchvision) and DINOv2, CLIP (timm),
                       each with a 27-class head; checkpoint save/load
  engine.py            training loop, prediction, metrics
scripts/
  download_data.sh     clone both datasets into data/
  prepare_splits.py    fixed splits -> data/splits/*.csv
  train.py             train on PlantVillage or fine-tune on k field images; evaluates on lab + field test
  evaluate.py          evaluate a run on any test set, plot confusion matrix
  summarize_runs.py    collect all runs into outputs/results.csv
  gradcam.py           Grad-CAM figures + share of attention on the leaf
  leaf_crops.py        whole photo vs single-leaf crops (PlantDoc boxes)
  check_duplicates.py  perceptual-hash check for near-duplicate images (leakage check)
  plot_results.py      report figures + mean ± std tables -> outputs/figures/
  plot_dataset_examples.py  example images from both datasets -> outputs/figures/fig0_datasets.png
  prepare_leaf_split.py  PlantVillage split by physical leaf -> data/splits/plantvillage_leaf.csv
  paired_stats.py      paired bootstrap comparisons, per-class accuracy (saved predictions only)
  summarize_backbones.py  backbone tables -> outputs/backbones.md
  run_baseline.sh, run_exp2.sh, run_exp3.sh, run_exp3_lr.sh, run_extra_checks.sh,
  run_backbones.sh, run_backbones_probe.sh
                       the exact experiment batches we ran (3 seeds each)
data/                  datasets and split files (only the split files are committed)
outputs/runs/<name>/   config, training history, metrics, predictions per run
```

Model checkpoints (`*.pt`) are not committed.

## Data and splits

- **Label space.** Only the 27 classes present in both datasets are used
  (`plantshift/classes.py`). PlantDoc's "spider mites" class is dropped (2 images).
- **PlantVillage.** 80/10/10 train/val/test per class. The color, grayscale and
  segmented copies of one leaf always share a split.
- **PlantDoc.** The official test split has only 236 images, so its train and test
  folders are pooled and exact duplicate files removed. Per class, 20 images are
  reserved for few-shot fine-tuning; everything else is the field test set. The
  field test set is never used for training or model selection.

## Running

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/prepare_splits.py
```

Each script runs all 3 seeds with the settings reported in the paper. The
scripts call `python`; set `PY=...` to use another interpreter.

```bash
bash scripts/run_baseline.sh       # Experiment 1: baseline and the lab -> field gap
bash scripts/run_exp2.sh           # Experiment 2: background, color, strong augmentation
python scripts/leaf_crops.py prepare     # Experiment 3: framing (needs PlantDoc-Object-Detection-Dataset in data/)
python scripts/leaf_crops.py evaluate --runs baseline_color strong_aug
bash scripts/run_exp3.sh           # Experiment 4: few-shot fine-tuning
bash scripts/run_exp3_lr.sh        #   same learning rate for PlantVillage and ImageNet starts
bash scripts/run_extra_checks.sh   # leaf-level split, grayscale field test, linear probe, Grad-CAM
bash scripts/run_backbones.sh      # Experiment 5: five more backbones (ARCHS="resnet50" for one)
bash scripts/run_backbones_probe.sh  #   frozen backbones trained on PlantVillage

python scripts/check_duplicates.py
python scripts/summarize_runs.py
python scripts/summarize_backbones.py
python scripts/plot_results.py
```

A single run, e.g. the baseline with one seed:

```bash
python scripts/train.py --name baseline_color_s0 --variant color --seed 0
```

The field test set is small, so single numbers are noisy; report mean ± std over seeds.

Live training curves: `tensorboard --logdir outputs/runs`.

Runs on CUDA, Apple MPS or CPU (picked automatically). The DINOv2 and CLIP
weights are downloaded through `timm` on first use. Set `PLANTSHIFT_DATA` /
`PLANTSHIFT_OUTPUT` to keep data or results somewhere else.

## Datasets

- PlantVillage: Hughes and Salathé, 2015, https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc: Singh et al., CoDS-COMAD 2020, https://github.com/pratikkayal/PlantDoc-Dataset
