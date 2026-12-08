"""Paired comparisons and per-class / per-crop breakdowns from saved predictions.

All models are tested on the same field photos, so two settings are compared
photo by photo: each photo's correctness is averaged over the 3 seeds, and a
bootstrap over photos (resampling the same photos for both settings) gives a
95% interval for the accuracy difference. No model is run.

Writes outputs/paired_stats.md.

Usage: python scripts/paired_stats.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.classes import CLASS_NAMES, short_name  # noqa: E402
from plantshift.utils import OUTPUT_ROOT  # noqa: E402

SEEDS = (0, 1, 2)
N_BOOT = 5000

# (setting A, setting B): run names without the _s<seed> suffix.
FIELD_PAIRS = [
    ("segmented", "baseline_color"),
    ("strong_aug", "baseline_color"),
    ("baseline_color_leafsplit", "baseline_color"),
    *[(f"fs_{init}_full-lr3e-4_k{k}", f"fs_imagenet_full_k{k}")
      for k in (5, 10, 20) for init in ("baseline_color", "strong_aug")],
    *[(f"fs_baseline_color_headbn_k{k}", f"fs_imagenet_headbn_k{k}") for k in (5, 10, 20)],
    *[(f"fs_baseline_color_head_k{k}", f"fs_baseline_color_headbn_k{k}") for k in (5, 10, 20)],
]
# Leaf-crop comparisons: (run group, column A, column B), or (group A, group B, column).
CROP_WITHIN = [(g, "crop_frac_correct", "whole_correct") for g in ("baseline_color", "segmented", "strong_aug")] + \
              [(g, "avg_correct", "whole_correct") for g in ("baseline_color", "segmented", "strong_aug")]
CROP_BETWEEN = [("strong_aug", "baseline_color", "crop_frac_correct"),
                ("strong_aug", "baseline_color", "whole_correct")]


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def field_correct(group):
    """photo path -> mean correctness over seeds, or None if a seed is missing."""
    per_seed = []
    for s in SEEDS:
        p = OUTPUT_ROOT / "runs" / f"{group}_s{s}" / "predictions_plantdoc_test.csv"
        if not p.exists():
            return None
        per_seed.append({r["path"]: int(r["label"] == r["pred"]) for r in read_rows(p)})
    return {k: np.mean([d[k] for d in per_seed]) for k in per_seed[0]}


def crop_table(group):
    per_seed = []
    for s in SEEDS:
        p = OUTPUT_ROOT / "runs" / f"{group}_s{s}" / "leaf_crops_per_photo.csv"
        if not p.exists():
            return None
        per_seed.append({r["image_path"]: r for r in read_rows(p)})
    return {k: {c: np.mean([float(d[k][c]) for d in per_seed])
                for c in ("whole_correct", "crop_frac_correct", "avg_correct")} for k in per_seed[0]}


def paired_diff(a, b, rng):
    """Mean of a - b (in points) and a 95% bootstrap interval over items."""
    d = 100 * (np.asarray(a) - np.asarray(b))
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boot = d[idx].mean(1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def fmt(a_mean, b_mean, diff):
    m, lo, hi = diff
    flag = "" if lo <= 0 <= hi else " *"
    return f"{a_mean:.1f} | {b_mean:.1f} | {m:+.1f} | [{lo:+.1f}, {hi:+.1f}]{flag}"


def main():
    rng = np.random.default_rng(0)
    out = ["# Paired comparisons (field test, mean over 3 seeds, %)", "",
           "Difference = A - B; 95% bootstrap interval over photos. * = interval excludes 0.", "",
           "| A | B | acc A | acc B | A - B | 95% CI |", "|---|---|---|---|---|---|"]
    cache = {}
    for a, b in FIELD_PAIRS:
        for g in (a, b):
            if g not in cache:
                cache[g] = field_correct(g)
        if cache[a] is None or cache[b] is None:
            print(f"skip {a} vs {b}: runs missing")
            continue
        keys = sorted(cache[a])
        xa, xb = [cache[a][k] for k in keys], [cache[b][k] for k in keys]
        out.append(f"| {a} | {b} | " + fmt(100 * np.mean(xa), 100 * np.mean(xb), paired_diff(xa, xb, rng)) + " |")

    out += ["", "# Leaf crops (photo level: every photo counts once)", "",
            "| Model | A | B | acc A | acc B | A - B | 95% CI |", "|---|---|---|---|---|---|---|"]
    crops = {}
    for g, ca, cb in CROP_WITHIN:
        crops.setdefault(g, crop_table(g))
        if crops[g] is None:
            print(f"skip crops {g}: per-photo files missing")
            continue
        t = list(crops[g].values())
        xa, xb = [r[ca] for r in t], [r[cb] for r in t]
        out.append(f"| {g} | {ca} | {cb} | " + fmt(100 * np.mean(xa), 100 * np.mean(xb), paired_diff(xa, xb, rng)) + " |")
    for ga, gb, c in CROP_BETWEEN:
        for g in (ga, gb):
            crops.setdefault(g, crop_table(g))
        if crops[ga] is None or crops[gb] is None:
            continue
        keys = sorted(crops[ga])
        xa, xb = [crops[ga][k][c] for k in keys], [crops[gb][k][c] for k in keys]
        out.append(f"| {ga} vs {gb} | {c} | {c} | " +
                   fmt(100 * np.mean(xa), 100 * np.mean(xb), paired_diff(xa, xb, rng)) + " |")

    # Per class and per species, baseline vs 20 field images per class.
    groups = [("baseline_color", "PV baseline"), ("fs_imagenet_full_k20", "ImageNet + 20/class"),
              ("fs_baseline_color_full-lr3e-4_k20", "PV + 20/class")]
    per_class = {}
    for g, _ in groups:
        acc, n = defaultdict(list), {}
        for s in SEEDS:
            rows = read_rows(OUTPUT_ROOT / "runs" / f"{g}_s{s}" / "predictions_plantdoc_test.csv")
            by = defaultdict(list)
            for r in rows:
                by[int(r["label"])].append(r["label"] == r["pred"])
            for c, v in by.items():
                acc[c].append(np.mean(v))
                n[c] = len(v)
        per_class[g] = ({c: 100 * np.mean(v) for c, v in acc.items()}, n)
    n = per_class["baseline_color"][1]
    out += ["", "# Field accuracy per class (mean over 3 seeds, %)", "",
            "| Class | n | " + " | ".join(lab for _, lab in groups) + " |",
            "|---|---|" + "---|" * len(groups)]
    order = sorted(n, key=lambda c: -per_class["baseline_color"][0][c])
    for c in order:
        out.append(f"| {short_name(CLASS_NAMES[c])} | {n[c]} | " +
                   " | ".join(f"{per_class[g][0][c]:.1f}" for g, _ in groups) + " |")

    # Species accuracy: right crop, disease ignored.
    species = [name.split("___")[0] for name in CLASS_NAMES]
    out += ["", "# Joint (crop + disease) vs species-only accuracy (mean over 3 seeds, %)", "",
            "| Model | joint | species only |", "|---|---|---|"]
    for g, lab in groups:
        joint, sp = [], []
        for s in SEEDS:
            rows = read_rows(OUTPUT_ROOT / "runs" / f"{g}_s{s}" / "predictions_plantdoc_test.csv")
            joint.append(np.mean([r["label"] == r["pred"] for r in rows]))
            sp.append(np.mean([species[int(r["label"])] == species[int(r["pred"])] for r in rows]))
        out.append(f"| {lab} | {100 * np.mean(joint):.1f} | {100 * np.mean(sp):.1f} |")

    (OUTPUT_ROOT / "paired_stats.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
