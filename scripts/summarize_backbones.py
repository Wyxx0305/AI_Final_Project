"""Compare the larger backbones (scripts/run_backbones.sh) with the ResNet-18 runs.

Everything comes from saved predictions; no model is run. Mean ± std over the 3 seeds
(population std, as in the other tables). Paired differences against ResNet-18 use the
same photo-level bootstrap as paired_stats.py (each photo's correctness averaged over
seeds, 5,000 resamples of the photos).

Writes outputs/backbones.md.
Usage: python scripts/summarize_backbones.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.classes import CLASS_NAMES  # noqa: E402
from plantshift.utils import OUTPUT_ROOT  # noqa: E402

SEEDS = (0, 1, 2)
N_BOOT = 5000
KS = (5, 10, 20)
# arch -> (label, parameters, pre-training)
BACKBONES = {
    "resnet18": ("ResNet-18", "11M", "ImageNet-1k, supervised"),
    "resnet50": ("ResNet-50", "24M", "ImageNet-1k, supervised"),
    "convnext_tiny": ("ConvNeXt-T", "28M", "ImageNet-1k, supervised"),
    "vit_b_16": ("ViT-B/16", "86M", "ImageNet-1k, supervised"),
    "dinov2_vitb14": ("DINOv2 ViT-B/14", "86M", "LVD-142M, self-supervised"),
    "clip_vitb16": ("CLIP ViT-B/16", "86M", "400M image-text pairs"),
}
RUNS = OUTPUT_ROOT / "runs"


def pv_group(arch):
    """Run group (name without _s<seed>) of the PlantVillage-trained model."""
    if arch == "resnet18":
        return "baseline_color"
    for lr in ("3e-4", "1e-4"):
        if all((RUNS / f"bb_{arch}_lr{lr}_s{s}" / "summary.json").exists() for s in SEEDS):
            return f"bb_{arch}_lr{lr}"
    return None


def fs_group(arch, mode, k):
    """mode 'full' = all layers, 'probe' = linear probe; both start from pre-trained weights."""
    if arch == "resnet18":
        return f"fs_imagenet_{'full' if mode == 'full' else 'headbn'}_k{k}"
    return f"fs_{arch}_pre_{'full' if mode == 'full' else 'headbn'}_k{k}"


def have(group):
    return group is not None and all((RUNS / f"{group}_s{s}" / "summary.json").exists() for s in SEEDS)


def summaries(group):
    return [json.load(open(RUNS / f"{group}_s{s}" / "summary.json")) for s in SEEDS]


def ms(values):
    v = 100 * np.asarray(values)
    return f"{v.mean():.1f} ± {v.std():.1f}"


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def field_correct(group):
    per_seed = [{r["path"]: int(r["label"] == r["pred"])
                 for r in read_rows(RUNS / f"{group}_s{s}" / "predictions_plantdoc_test.csv")} for s in SEEDS]
    return {k: np.mean([d[k] for d in per_seed]) for k in per_seed[0]}


def species_acc(group):
    species = [name.split("___")[0] for name in CLASS_NAMES]
    out = []
    for s in SEEDS:
        rows = read_rows(RUNS / f"{group}_s{s}" / "predictions_plantdoc_test.csv")
        out.append(np.mean([species[int(r["label"])] == species[int(r["pred"])] for r in rows]))
    return out


def paired(group_a, group_b, rng):
    a, b = field_correct(group_a), field_correct(group_b)
    keys = sorted(a)
    d = 100 * (np.array([a[k] for k in keys]) - np.array([b[k] for k in keys]))
    boot = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    flag = "" if lo <= 0 <= hi else " *"
    return f"{d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]{flag}"


def leaf_crop_stats(group):
    vals = {"whole": [], "crop": [], "avg": []}
    for s in SEEDS:
        f = RUNS / f"{group}_s{s}" / "leaf_crops.json"
        if not f.exists():
            return None
        lc = json.load(open(f))
        vals["whole"].append(lc["whole_image_acc"])
        vals["crop"].append(lc["single_crop_acc_per_photo"])
        vals["avg"].append(lc["crops_averaged_acc"])
    return vals


def main():
    rng = np.random.default_rng(0)
    archs = [a for a in BACKBONES if have(pv_group(a)) or have(fs_group(a, "full", 20))]
    out = ["# Larger backbones vs ResNet-18 (field = PlantDoc test, 2,024 photos; %, mean ± std over 3 seeds)", ""]

    out += ["## Trained on PlantVillage colour images (Experiment 1)", "",
            "| Backbone | Params | Pre-training | lr | Lab test | Field test | Field macro-F1 | Species only | "
            "Field vs ResNet-18 (95% CI) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for a in archs:
        g = pv_group(a)
        if not have(g):
            continue
        lab, params, pre = BACKBONES[a]
        s = summaries(g)
        lr = "3e-4" if a == "resnet18" else g.rsplit("_lr", 1)[1]
        vs = "–" if a == "resnet18" else paired(g, "baseline_color", rng)
        out.append(f"| {lab} | {params} | {pre} | {lr} | {ms([x['plantvillage_test']['accuracy'] for x in s])} | "
                   f"{ms([x['plantdoc_test']['accuracy'] for x in s])} | "
                   f"{ms([x['plantdoc_test']['macro_f1'] for x in s])} | {ms(species_acc(g))} | {vs} |")

    # Frozen backbone on PlantVillage (run_backbones_probe.sh): only the last layer is trained.
    probe = [a for a in BACKBONES if have(f"pvprobe_{a}")]
    if probe:
        out += ["", "## Frozen backbone trained on PlantVillage (last layer only) vs full fine-tuning", "",
                "| Backbone | Lab test | Field test | Field macro-F1 | One leaf crop (per photo) | "
                "Field: frozen - full fine-tuning (95% CI) |",
                "|---|---|---|---|---|---|"]
        for a in probe:
            g = f"pvprobe_{a}"
            s = summaries(g)
            v = leaf_crop_stats(g)
            full = pv_group(a)
            vs = paired(g, full, rng) if have(full) else "…"
            out.append(f"| {BACKBONES[a][0]} | {ms([x['plantvillage_test']['accuracy'] for x in s])} | "
                       f"{ms([x['plantdoc_test']['accuracy'] for x in s])} | "
                       f"{ms([x['plantdoc_test']['macro_f1'] for x in s])} | "
                       f"{ms(v['crop']) if v else '…'} | {vs} |")

    out += ["", "## Whole photo vs leaf crops, PlantVillage-trained models (Experiment 3)", "",
            "| Backbone | Whole photo | One leaf crop (per photo) | All crops averaged |", "|---|---|---|---|"]
    for a in archs:
        g = pv_group(a)
        v = leaf_crop_stats(g) if have(g) else None
        if v:
            out.append(f"| {BACKBONES[a][0]} | {ms(v['whole'])} | {ms(v['crop'])} | {ms(v['avg'])} |")

    for mode, title in (("full", "all layers fine-tuned"), ("probe", "linear probe (frozen backbone)")):
        out += ["", f"## Few-shot from pre-trained weights, {title} (Experiment 4)", "",
                "| Backbone | " + " | ".join(f"k={k}" for k in KS) + " | k=20 vs ResNet-18 (95% CI) |",
                "|---|" + "---|" * len(KS) + "---|"]
        for a in archs:
            cells = []
            for k in KS:
                g = fs_group(a, mode, k)
                cells.append(ms([x["plantdoc_test"]["accuracy"] for x in summaries(g)]) if have(g) else "…")
            g20, r20 = fs_group(a, mode, 20), fs_group("resnet18", mode, 20)
            vs = "–" if a == "resnet18" or not have(g20) else paired(g20, r20, rng)
            out.append(f"| {BACKBONES[a][0]} | " + " | ".join(cells) + f" | {vs} |")

    out += ["", "* = 95% interval excludes 0. ResNet-18 rows are the existing runs "
            "(baseline_color, fs_imagenet_full_k*, fs_imagenet_headbn_k*)."]
    (OUTPUT_ROOT / "backbones.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
