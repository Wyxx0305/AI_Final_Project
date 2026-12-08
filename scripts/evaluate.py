"""Evaluate a saved model on any test set and plot its confusion matrix.

Test sets:
  plantdoc                 field images (PlantDoc held-out test split)
  plantdoc_gray            the same field images converted to grayscale
  pv_color / pv_grayscale / pv_segmented
                           PlantVillage test split in that version

Example (does the colour model still work when the background is removed?):
  python scripts/evaluate.py --run baseline_color --sets pv_color pv_segmented plantdoc
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift import data  # noqa: E402
from plantshift.classes import CLASS_NAMES, short_name  # noqa: E402
from plantshift.engine import compute_metrics, predict  # noqa: E402
from plantshift.model import load_checkpoint, norm_stats  # noqa: E402
from plantshift.utils import OUTPUT_ROOT, get_device, save_json  # noqa: E402


def items_for(test_set):
    if test_set in ("plantdoc", "plantdoc_gray"):
        return data.plantdoc_items("test")
    variant = test_set.removeprefix("pv_")
    return data.plantvillage_items("test", variant)


def plot_confusion(cm, title, path):
    cm = np.asarray(cm, dtype=float)
    row_sum = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    names = [short_name(c) for c in CLASS_NAMES]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name under outputs/runs/")
    ap.add_argument("--sets", nargs="+", default=["plantdoc"],
                    choices=["plantdoc", "plantdoc_gray", "pv_color", "pv_grayscale", "pv_segmented"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    run_dir = OUTPUT_ROOT / "runs" / args.run
    model, ckpt = load_checkpoint(run_dir / "model.pt", device)
    norm = norm_stats(ckpt["arch"])

    for test_set in args.sets:
        items = items_for(test_set)
        loader = data.make_loader(items, data.eval_transform(grayscale=test_set == "plantdoc_gray", norm=norm),
                                  args.batch_size, False, args.workers)
        y_true, y_pred, _ = predict(model, loader, device)
        m = compute_metrics(y_true, y_pred)
        save_json(m, run_dir / f"eval_{test_set}.json")
        plot_confusion(m["confusion_matrix"],
                       f"{args.run} on {test_set}: acc {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}",
                       run_dir / f"confusion_{test_set}.png")
        print(f"{args.run:>20s} | {test_set:<13s} | n={m['n']:5d} "
              f"acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
