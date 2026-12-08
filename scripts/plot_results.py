"""Figures and mean ± std tables for the report/slides, from everything in outputs/runs/.

  python scripts/plot_results.py

Writes outputs/figures/:
  fig1_gap.png          lab vs field accuracy for each PlantVillage training method
  fig2_cross_test.png   training method x test set accuracy grid
  fig3_fewshot.png      field accuracy vs number of labelled field images per class
  fig4_leaf_crops.png   same field photos: whole image vs single-leaf crops
  tables.md             the numbers behind the figures (mean ± std over seeds)
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.classes import NUM_CLASSES  # noqa: E402
from plantshift.utils import OUTPUT_ROOT, load_json  # noqa: E402

FIG_DIR = OUTPUT_ROOT / "figures"
# Categorical colours in fixed order (validated colour-blind-safe sequence).
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

PV_METHODS = [  # (run prefix, label)
    ("baseline_color", "Colour (baseline)"),
    ("segmented", "Segmented (no background)"),
    ("grayscale", "Grayscale"),
    ("strong_aug", "Colour + strong aug."),
]
TEST_SETS = [("pv_color", "PV colour"), ("pv_segmented", "PV segmented"),
             ("pv_grayscale", "PV grayscale"), ("plantdoc", "PlantDoc (field)")]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def collect():
    """group name (run name without _s<seed>) -> metric key -> list over seeds."""
    groups = defaultdict(lambda: defaultdict(list))
    for run_dir in sorted((OUTPUT_ROOT / "runs").iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", run_dir.name)
        if not m or not (run_dir / "summary.json").exists():
            continue
        g = groups[m.group(1)]
        s = load_json(run_dir / "summary.json")
        g["lab"].append(s["plantvillage_test"]["accuracy"])
        g["field"].append(s["plantdoc_test"]["accuracy"])
        g["field_f1"].append(s["plantdoc_test"]["macro_f1"])
        if (run_dir / "leaf_crops.json").exists():
            lc = load_json(run_dir / "leaf_crops.json")
            for key in ("whole_image_acc", "single_crop_acc_per_photo", "crops_averaged_acc"):
                g[key].append(lc[key])
        for key, _ in TEST_SETS:
            f = run_dir / f"eval_{key}.json"
            if f.exists():
                g[key].append(load_json(f)["accuracy"])
    return groups


def ms(values):
    return 100 * np.mean(values), 100 * np.std(values)


def fig_gap(groups, lines):
    methods = [(k, lab) for k, lab in PV_METHODS if k in groups]
    x = np.arange(len(methods))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (metric, label) in enumerate([("lab", "Lab test (PlantVillage)"), ("field", "Field test (PlantDoc)")]):
        stats = [ms(groups[k][metric]) for k, _ in methods]
        bars = ax.bar(x + (i - 0.5) * w, [s[0] for s in stats], w - 0.02, yerr=[s[1] for s in stats],
                      color=C[i], label=label, capsize=3, error_kw={"ecolor": TEXT2, "lw": 1})
        for b, (m, _) in zip(bars, stats):
            ax.text(b.get_x() + b.get_width() / 2, m + 2, f"{m:.1f}", ha="center", fontsize=8, color=TEXT)
    ax.axhline(100 / NUM_CLASSES, color=TEXT2, ls="--", lw=1)
    ax.text(-0.45, 100 / NUM_CLASSES + 1.5, "chance (3.7%)", ha="left", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [lab for _, lab in methods])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Near-perfect in the lab, about 1 in 5 correct in the field", color=TEXT, loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.9))
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_gap.png", dpi=200)
    plt.close(fig)

    lines += ["## PlantVillage-trained models (mean ± std over 3 seeds, %)", "",
              "| Training | Lab test | Field test | Field macro-F1 |", "|---|---|---|---|"]
    for k, lab in methods:
        g = groups[k]
        lines.append(f"| {lab} | {ms(g['lab'])[0]:.1f} ± {ms(g['lab'])[1]:.1f} | "
                     f"{ms(g['field'])[0]:.1f} ± {ms(g['field'])[1]:.1f} | "
                     f"{ms(g['field_f1'])[0]:.1f} ± {ms(g['field_f1'])[1]:.1f} |")
    lines.append("")


def fig_cross(groups, lines):
    methods = [(k, lab) for k, lab in PV_METHODS if k in groups and groups[k]["pv_color"]]
    grid = np.array([[ms(groups[k][t])[0] for t, _ in TEST_SETS] for k, _ in methods])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=10,
                    color="white" if grid[i, j] > 60 else TEXT)
    ax.set_xticks(range(len(TEST_SETS)), [lab for _, lab in TEST_SETS])
    ax.set_yticks(range(len(methods)), [lab for _, lab in methods])
    ax.set_xlabel("Test set")
    ax.set_ylabel("Trained on")
    ax.set_title("Accuracy (%) when train and test conditions differ", color=TEXT, loc="left")
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cross_test.png", dpi=200)
    plt.close(fig)

    lines += ["## Train condition x test condition (accuracy %, mean ± std)", "",
              "| Trained on | " + " | ".join(lab for _, lab in TEST_SETS) + " |",
              "|---|" + "---|" * len(TEST_SETS)]
    for k, lab in methods:
        cells = [f"{ms(groups[k][t])[0]:.1f} ± {ms(groups[k][t])[1]:.1f}" for t, _ in TEST_SETS]
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines.append("")


def fig_fewshot(groups, lines):
    ks = [5, 10, 20]
    series = [  # (label, group-name pattern, k=0 starting point or None)
        # All "all layers" curves use lr 3e-4 so they are directly comparable
        # (the lr 1e-4 runs are listed in the table only).
        ("PV baseline → last layer", "fs_baseline_color_head_k{k}", "baseline_color"),
        ("PV baseline → all layers", "fs_baseline_color_full-lr3e-4_k{k}", "baseline_color"),
        ("PV strong aug. → last layer", "fs_strong_aug_head_k{k}", "strong_aug"),
        ("PV strong aug. → all layers", "fs_strong_aug_full-lr3e-4_k{k}", "strong_aug"),
        ("ImageNet only → all layers", "fs_imagenet_full_k{k}", None),
    ]
    table_only = [
        ("PV baseline → all layers (lr 1e-4)", "fs_baseline_color_full_k{k}", "baseline_color"),
        ("PV strong aug. → all layers (lr 1e-4)", "fs_strong_aug_full_k{k}", "strong_aug"),
    ]
    series = [s for s in series if any(s[1].format(k=k) in groups for k in ks)]
    if not series:
        print("no few-shot runs yet, skipping fig3")
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    lines += ["## Few-shot fine-tuning on PlantDoc (field accuracy %, mean ± std)", "",
              "| Start → fine-tune | k=0 | k=5 | k=10 | k=20 |", "|---|---|---|---|---|"]
    for i, (label, pattern, start) in enumerate(series):
        xs, mean, std = [], [], []
        if start and start in groups:
            xs.append(0)
            m, s = ms(groups[start]["field"])
            mean.append(m)
            std.append(s)
        for k in ks:
            g = groups.get(pattern.format(k=k))
            if g:
                xs.append(k)
                m, s = ms(g["field"])
                mean.append(m)
                std.append(s)
        mean, std = np.array(mean), np.array(std)
        ax.fill_between(xs, mean - std, mean + std, color=C[i], alpha=0.12, lw=0)
        ax.plot(xs, mean, color=C[i], lw=2, marker="o", ms=6, label=label,
                markeredgecolor="white", markeredgewidth=1.5)
        cells = {x: f"{m:.1f} ± {s:.1f}" for x, m, s in zip(xs, mean, std)}
        lines.append(f"| {label} | " + " | ".join(cells.get(k, "–") for k in [0] + ks) + " |")
    for label, pattern, start in table_only:
        cells = [f"{ms(groups[start]['field'])[0]:.1f} ± {ms(groups[start]['field'])[1]:.1f}"]
        for k in ks:
            g = groups.get(pattern.format(k=k))
            cells.append(f"{ms(g['field'])[0]:.1f} ± {ms(g['field'])[1]:.1f}" if g else "–")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    ax.axhline(100 / NUM_CLASSES, color=TEXT2, ls="--", lw=1)
    ax.text(20, 100 / NUM_CLASSES + 1, "chance", ha="right", fontsize=8, color=TEXT2)
    ax.set_xticks([0] + ks)
    ax.set_xlabel("Labelled field images per class used for fine-tuning")
    ax.set_ylabel("Field test accuracy (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("A few real field images help far more than any lab-side fix", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_fewshot.png", dpi=200)
    plt.close(fig)
    lines.append("")


def fig_crops(groups, lines):
    models = [("baseline_color", "PV colour\n(baseline)"), ("segmented", "PV segmented"),
              ("strong_aug", "PV colour +\nstrong aug."),
              ("fs_baseline_color_full-lr3e-4_k20", "PV baseline +\n20 field img/class"),
              ("fs_imagenet_full_k20", "ImageNet +\n20 field img/class")]
    models = [(k, lab) for k, lab in models if groups.get(k, {}).get("whole_image_acc")]
    if not models:
        print("no leaf-crop results yet, skipping fig4")
        return
    metrics = [("whole_image_acc", "Whole photo"), ("single_crop_acc_per_photo", "One leaf crop"),
               ("crops_averaged_acc", "All leaf crops averaged")]
    x = np.arange(len(models))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (key, label) in enumerate(metrics):
        stats = [ms(groups[k][key]) for k, _ in models]
        bars = ax.bar(x + (i - 1) * w, [m for m, _ in stats], w - 0.02, yerr=[s for _, s in stats],
                      color=C[i], label=label, capsize=2, error_kw={"ecolor": TEXT2, "lw": 1})
        for b, (m, _) in zip(bars, stats):
            ax.text(b.get_x() + b.get_width() / 2, m + 1.5, f"{m:.0f}", ha="center", fontsize=7, color=TEXT)
    ax.axvline(2.5, color=GRID, lw=1.5)
    ax.text(1, 64, "trained on lab images only", ha="center", fontsize=8, color=TEXT2)
    ax.text(3.5, 64, "fine-tuned on whole field photos", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [lab for _, lab in models], fontsize=8)
    ax.set_ylabel("Field accuracy (%)")
    ax.set_ylim(0, 68)
    ax.set_title("Cutting out single leaves helps, but most of the gap remains", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.92))
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_leaf_crops.png", dpi=200)
    plt.close(fig)

    lines += ["## Same PlantDoc photos, whole image vs leaf crops (accuracy %, mean ± std)", "",
              "| Model | Whole photo | One leaf crop | All crops averaged |", "|---|---|---|---|"]
    for k, lab in models:
        lab = lab.replace("\n", " ")
        lines.append(f"| {lab} | " + " | ".join(
            f"{ms(groups[k][key])[0]:.1f} ± {ms(groups[k][key])[1]:.1f}" for key, _ in metrics) + " |")
    lines.append("")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    groups = collect()
    lines = ["# Results", ""]
    fig_gap(groups, lines)
    fig_cross(groups, lines)
    fig_fewshot(groups, lines)
    fig_crops(groups, lines)
    (FIG_DIR / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nfigures in {FIG_DIR}")


if __name__ == "__main__":
    main()
