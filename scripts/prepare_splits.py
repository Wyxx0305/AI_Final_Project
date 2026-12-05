"""Build the fixed train/val/test splits used by every experiment.

PlantVillage (lab): the 27 shared classes, split 80/10/10 per class. A leaf image
and its grayscale/segmented copies always land in the same split.

PlantDoc (field): its official test set has only ~236 images (4-12 per class),
too few for stable numbers. We pool its train and test folders, drop exact
duplicate files, and per class put FEWSHOT_POOL images aside for the few-shot
fine-tuning experiment; all remaining images form the field test set. The
model never trains on PlantDoc except in the few-shot experiment, and that
only uses the "fewshot" rows.

Usage: python scripts/prepare_splits.py
"""
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.classes import CLASS_TO_IDX, PLANTDOC_TO_PLANTVILLAGE  # noqa: E402
from plantshift.utils import DATA_ROOT, SPLIT_DIR  # noqa: E402

SEED = 0
PV_FRACTIONS = (0.8, 0.1, 0.1)  # train / val / test
FEWSHOT_POOL = 20  # images per class reserved for few-shot fine-tuning
IMG_EXT = {".jpg", ".jpeg", ".png"}

PV_RAW = DATA_ROOT / "PlantVillage-Dataset" / "raw"
PD_ROOT = DATA_ROOT / "PlantDoc-Dataset"


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def rel(p: Path) -> str:
    return p.relative_to(DATA_ROOT).as_posix()


def build_plantvillage(rng):
    rows = []
    for pv_class in sorted(CLASS_TO_IDX):
        color = list_images(PV_RAW / "color" / pv_class)
        gray = {p.stem: p for p in list_images(PV_RAW / "grayscale" / pv_class)}
        seg = {}
        for p in list_images(PV_RAW / "segmented" / pv_class):
            stem = p.stem.removesuffix("_final_masked")
            seg[stem] = p
            # In Corn Common_rust the colour files lack the "<uuid>___" prefix
            # that the segmented files have, so also index by the part after it.
            seg.setdefault(stem.split("___")[-1], p)

        rng.shuffle(color)
        n = len(color)
        n_train, n_val = int(n * PV_FRACTIONS[0]), int(n * PV_FRACTIONS[1])
        for i, p in enumerate(color):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            rows.append({
                "image_id": p.stem,
                "class_name": pv_class,
                "label": CLASS_TO_IDX[pv_class],
                "split": split,
                "path_color": rel(p),
                "path_grayscale": rel(gray[p.stem]) if p.stem in gray else "",
                "path_segmented": rel(seg[p.stem]) if p.stem in seg else "",
            })
    return rows


def readable(p: Path) -> bool:
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False


def build_plantdoc(rng):
    by_class = defaultdict(list)
    seen_hashes, n_dup, n_bad = set(), 0, 0
    for orig_split in ("train", "test"):
        for pd_class, pv_class in sorted(PLANTDOC_TO_PLANTVILLAGE.items()):
            folder = PD_ROOT / orig_split / pd_class
            if not folder.is_dir():
                continue
            for p in list_images(folder):
                h = hashlib.md5(p.read_bytes()).hexdigest()
                if h in seen_hashes:
                    n_dup += 1
                    continue
                if not readable(p):
                    n_bad += 1
                    continue
                seen_hashes.add(h)
                by_class[pv_class].append((p, pd_class, orig_split))
    print(f"PlantDoc: dropped {n_dup} duplicate files and {n_bad} unreadable files")

    rows = []
    for pv_class in sorted(by_class):
        items = by_class[pv_class]
        rng.shuffle(items)
        for rank, (p, pd_class, orig_split) in enumerate(items):
            in_pool = rank < FEWSHOT_POOL
            rows.append({
                "path": rel(p),
                "plantdoc_class": pd_class,
                "class_name": pv_class,
                "label": CLASS_TO_IDX[pv_class],
                "split": "fewshot" if in_pool else "test",
                "fewshot_rank": rank if in_pool else -1,
                "original_split": orig_split,
            })
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    for p in (PV_RAW / "color", PD_ROOT / "train"):
        if not p.is_dir():
            sys.exit(f"Missing {p}. Run scripts/download_data.sh first.")

    pv = build_plantvillage(random.Random(SEED))
    pd = build_plantdoc(random.Random(SEED))
    write_csv(pv, SPLIT_DIR / "plantvillage.csv")
    write_csv(pd, SPLIT_DIR / "plantdoc.csv")

    print("PlantVillage:", dict(Counter(r["split"] for r in pv)),
          "| missing segmented:", sum(not r["path_segmented"] for r in pv),
          "| missing grayscale:", sum(not r["path_grayscale"] for r in pv))
    print("PlantDoc:    ", dict(Counter(r["split"] for r in pd)))
    test_counts = Counter(r["class_name"] for r in pd if r["split"] == "test")
    print("PlantDoc test images per class: min", min(test_counts.values()),
          "max", max(test_counts.values()))
    print(f"Wrote {SPLIT_DIR}/plantvillage.csv and plantdoc.csv")


if __name__ == "__main__":
    main()
