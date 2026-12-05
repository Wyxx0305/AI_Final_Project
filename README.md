# From Lab to Field: Diagnosing and Reducing Domain Shift in Plant Disease Classification

A model trained on PlantVillage (single leaves, plain background, controlled light)
is tested on PlantDoc (real field photos). We measure how much accuracy is lost,
find out why, and compare cheap ways to recover it.

## Project layout

```
plantshift/            shared code
  classes.py           PlantDoc -> PlantVillage class mapping (27 shared classes)
  data.py              datasets, transforms (basic / strong augmentation)
  model.py             ResNet-18/50 with a 27-class head, checkpoint save/load
  engine.py            training loop, prediction, metrics
scripts/
  download_data.sh     clone both datasets into data/
  prepare_splits.py    fixed splits -> data/splits/*.csv
  train.py             train on PlantVillage or fine-tune on k field images; evaluates on lab + field test
  evaluate.py          evaluate a run on any test set, plot confusion matrix
  summarize_runs.py    collect all runs into outputs/results.csv
  gradcam.py           Grad-CAM figures + share of attention on the leaf
  leaf_crops.py        Experiment 4: whole photo vs single-leaf crops (PlantDoc boxes)
  check_duplicates.py  perceptual-hash check for near-duplicate images (leakage check)
  plot_results.py      report figures + mean ± std tables -> outputs/figures/
  run_baseline.sh, run_exp2.sh, run_exp3.sh, run_exp3_lr.sh
                       the exact experiment batches we ran (3 seeds each)
data/                  datasets and split files (not committed)
outputs/runs/<name>/   config, training history, model, metrics, predictions per run
```

## Data and splits

- **Label space.** Only the 27 classes present in both datasets are used
  (`plantshift/classes.py`). PlantDoc's "spider mites" class is dropped (2 images).
- **PlantVillage.** 80/10/10 train/val/test per class. The colour, grayscale and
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

# Experiment 1: baseline and the lab -> field gap
python scripts/train.py --name baseline_color --variant color

# Experiment 2: what is the model relying on?
python scripts/train.py --name pv_segmented --variant segmented
python scripts/train.py --name pv_grayscale --variant grayscale
python scripts/evaluate.py --run baseline_color --sets pv_color pv_segmented pv_grayscale plantdoc
python scripts/gradcam.py --run baseline_color

# Experiment 3: fixes
python scripts/train.py --name strong_aug --variant color --aug strong
for k in 5 10 20; do
  python scripts/train.py --name fewshot_k$k --init outputs/runs/baseline_color/model.pt \
      --fewshot $k --epochs 15 --lr 1e-4
done

python scripts/check_duplicates.py

# Experiment 4: framing (needs PlantDoc-Object-Detection-Dataset cloned into data/)
python scripts/leaf_crops.py prepare
python scripts/leaf_crops.py evaluate --runs baseline_color strong_aug

python scripts/summarize_runs.py
python scripts/plot_results.py
```

Repeat key runs with `--seed 1` and `--seed 2` and report mean ± std: the field
test set is small, so single numbers are noisy.

Live training curves: `tensorboard --logdir outputs/runs`.

Runs on CUDA, Apple MPS or CPU (picked automatically). Set `PLANTSHIFT_DATA` /
`PLANTSHIFT_OUTPUT` to keep data or results somewhere else.
