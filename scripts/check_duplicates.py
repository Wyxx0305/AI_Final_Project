"""Look for near-duplicate images that could inflate results.

prepare_splits.py only removes byte-identical files. Many PlantDoc images were
collected from the web, so the same photo can appear twice at a different size
or JPEG quality. We compare perceptual hashes (dHash, 64 bits) and check:

  1. few-shot pool  vs  PlantDoc test   -> leakage into Experiment 3
  2. PlantDoc test  vs  PlantDoc test   -> repeated test images
  3. PlantDoc test  vs  PlantVillage    -> lab images hidden in the field test set

Two images count as near-duplicates when their hashes differ in <= --max-dist bits.

  python scripts/check_duplicates.py

Writes data/splits/near_duplicates.csv (every flagged pair),
data/splits/plantdoc_test_flagged.txt (test images to drop for a clean test set)
and outputs/figures/near_duplicate_pairs.png (examples, to check by eye).
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageFile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.data import read_csv  # noqa: E402
from plantshift.utils import DATA_ROOT, OUTPUT_ROOT, SPLIT_DIR  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(rel_path: str) -> int:
    """64-bit difference hash: is each pixel brighter than its right neighbour (9x8 grayscale)?"""
    img = Image.open(DATA_ROOT / rel_path).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = np.asarray(img, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hash_all(paths, workers):
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(dhash, paths, chunksize=64)), dtype=np.uint64)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two arrays of uint64 hashes -> (len(a), len(b))."""
    x = (a[:, None] ^ b[None, :]).view(np.uint8).reshape(len(a), len(b), 8)
    return POPCOUNT[x].sum(-1)


def pairs_within(dist, max_dist, same=False):
    if same:
        dist = dist.copy()
        dist[np.tril_indices(len(dist))] = 99  # each unordered pair once, no self-pairs
    return np.argwhere(dist <= max_dist)


def show_pairs(pairs, path, n=8):
    if not pairs:
        return
    pairs = sorted(pairs, key=lambda p: p["distance"])
    step = max(1, len(pairs) // n)
    pick = pairs[::step][:n]
    fig, axes = plt.subplots(2, len(pick), figsize=(2.4 * len(pick), 5), squeeze=False)
    for c, p in enumerate(pick):
        for r, key in enumerate(("path_a", "path_b")):
            ax = axes[r, c]
            ax.imshow(Image.open(DATA_ROOT / p[key]).convert("RGB"))
            ax.axis("off")
            ax.set_title(f"{p['kind']}\nd={p['distance']}" if r == 0 else Path(p[key]).parent.name, fontsize=7)
    fig.suptitle("Flagged near-duplicate pairs (top row vs bottom row)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dist", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    pd_rows = read_csv(SPLIT_DIR / "plantdoc.csv")
    pool = [r for r in pd_rows if r["split"] == "fewshot"]
    test = [r for r in pd_rows if r["split"] == "test"]
    pv = read_csv(SPLIT_DIR / "plantvillage.csv")

    print("hashing images ...")
    h_pool = hash_all([r["path"] for r in pool], args.workers)
    h_test = hash_all([r["path"] for r in test], args.workers)
    h_pv = hash_all([r["path_color"] for r in pv], args.workers)

    d_pool_test = hamming(h_pool, h_test)
    d_test_test = hamming(h_test, h_test)
    d_test_pv = np.concatenate([hamming(h_test, h_pv[i:i + 4000]) for i in range(0, len(h_pv), 4000)], axis=1)

    print("\nnearest-neighbour distance histogram (how many test images have a match within d bits):")
    print("  d   | in few-shot pool | other test image | in PlantVillage")
    tt = d_test_test.copy()
    np.fill_diagonal(tt, 99)
    for d in (0, 2, 4, 6, 8, 10):
        print(f"  <={d:<2} | {int((d_pool_test.min(0) <= d).sum()):16d} | "
              f"{int((tt.min(1) <= d).sum()):16d} | {int((d_test_pv.min(1) <= d).sum()):15d}")

    flagged_pairs = []
    for i, j in pairs_within(d_pool_test, args.max_dist):
        flagged_pairs.append({"kind": "pool-test", "path_a": pool[i]["path"], "path_b": test[j]["path"],
                              "same_label": pool[i]["label"] == test[j]["label"],
                              "distance": int(d_pool_test[i, j])})
    for i, j in pairs_within(d_test_test, args.max_dist, same=True):
        flagged_pairs.append({"kind": "test-test", "path_a": test[i]["path"], "path_b": test[j]["path"],
                              "same_label": test[i]["label"] == test[j]["label"],
                              "distance": int(d_test_test[i, j])})
    for i, j in pairs_within(d_test_pv, args.max_dist):
        flagged_pairs.append({"kind": "test-plantvillage", "path_a": test[i]["path"], "path_b": pv[j]["path_color"],
                              "same_label": test[i]["label"] == pv[j]["label"],
                              "distance": int(d_test_pv[i, j])})

    # A clean test set drops test images that have a near-duplicate in the few-shot
    # pool (Experiment 3 may have trained on them). PlantVillage matches are only
    # reported: at the default threshold they were all cross-label false alarms
    # (none within 4 bits), so they are not used for filtering.
    leak = {p["path_b"] for p in flagged_pairs if p["kind"] == "pool-test"}

    with open(SPLIT_DIR / "near_duplicates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "distance", "same_label", "path_a", "path_b"])
        w.writeheader()
        w.writerows(flagged_pairs)
    (SPLIT_DIR / "plantdoc_test_flagged.txt").write_text("\n".join(sorted(leak)) + ("\n" if leak else ""))
    show_pairs(flagged_pairs, OUTPUT_ROOT / "figures" / "near_duplicate_pairs.png")

    for kind in ("pool-test", "test-test", "test-plantvillage"):
        ps = [p for p in flagged_pairs if p["kind"] == kind]
        print(f"{kind:18s}: {len(ps)} pairs (same label: {sum(p['same_label'] for p in ps)})")
    print(f"test images to drop for a clean test set: {len(leak)} of {len(test)}")


if __name__ == "__main__":
    main()
