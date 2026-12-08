"""PlantVillage split by physical leaf -> data/splits/plantvillage_leaf.csv

PlantVillage often has several photos of the same leaf. The default split
(prepare_splits.py) shuffles single images, so a test image can show a leaf
whose other photos are in the training set. This script keeps all photos of
one leaf in the same split, using the leaf map published with the dataset
(leaf_grouping/leaf-map.json). Images the map does not cover, or covers
ambiguously, are treated as their own leaf.

Same columns as plantvillage.csv plus leaf_id, so every script can use it.

Usage: python scripts/prepare_leaf_split.py
"""
import csv
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift import data  # noqa: E402
from plantshift.utils import DATA_ROOT, SPLIT_DIR  # noqa: E402

SEED = 0
FRACTIONS = (0.8, 0.1, 0.1)  # train / val / test, counted in images
LEAF_MAP_URL = ("https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"
                "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf_grouping/leaf-map.json")
LEAF_MAP = DATA_ROOT / "plantvillage_leaf_map.json"


def leaf_id(row, leaf_map):
    """'<uuid>___FREC_Scab 3121' -> '<class>:::<leaf number>', or the image id if unknown."""
    key = row["image_id"].split("___")[-1].lower()
    ids = {v.split(":::")[1] for v in leaf_map.get(key, [])
           if v.split(":::")[0] == row["class_name"] and v.split(":::")[1] not in ("", "nan")}
    return f"{row['class_name']}:::{ids.pop()}" if len(ids) == 1 else row["image_id"]


def main():
    if not LEAF_MAP.exists():
        urllib.request.urlretrieve(LEAF_MAP_URL, LEAF_MAP)
    leaf_map = {k.lower(): v for k, v in json.loads(LEAF_MAP.read_text()).items()}
    rows = data.read_csv(SPLIT_DIR / "plantvillage.csv")

    rng = random.Random(SEED)
    by_class = defaultdict(lambda: defaultdict(list))
    for r in rows:
        r["leaf_id"] = leaf_id(r, leaf_map)
        by_class[r["class_name"]][r["leaf_id"]].append(r)

    # Per class, shuffle the leaves and fill train, then val, then test up to
    # the target number of images.
    for leaves in by_class.values():
        groups = list(leaves.values())
        rng.shuffle(groups)
        n = sum(len(g) for g in groups)
        seen = 0
        for g in groups:
            split = ("train" if seen < FRACTIONS[0] * n else
                     "val" if seen < (FRACTIONS[0] + FRACTIONS[1]) * n else "test")
            for r in g:
                r["split"] = split
            seen += len(g)

    out = SPLIT_DIR / "plantvillage_leaf.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n_mapped = sum(":::" in r["leaf_id"] for r in rows)
    splits_of_leaf = defaultdict(set)
    for r in rows:
        splits_of_leaf[r["leaf_id"]].add(r["split"])
    print(f"wrote {out}: {len(rows)} images, {n_mapped} mapped to "
          f"{len({r['leaf_id'] for r in rows if ':::' in r['leaf_id']})} leaves")
    for s in ("train", "val", "test"):
        print(f"  {s}: {sum(r['split'] == s for r in rows)}")
    print(f"  leaves in more than one split: {sum(len(v) > 1 for v in splits_of_leaf.values())}")


if __name__ == "__main__":
    main()
