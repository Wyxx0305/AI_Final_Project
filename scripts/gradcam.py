"""Where does the model look? Grad-CAM figures plus a "how much attention is on the leaf" score.

  python scripts/gradcam.py --run baseline_color_s0

Writes to outputs/runs/<run>/gradcam/:
  plantdoc_examples.png      field images: correct predictions (top) and mistakes (bottom)
  plantvillage_examples.png  lab test images
  cam_on_leaf.json           on PlantVillage test images, share of Grad-CAM mass that
                             falls on the leaf (leaf mask taken from the segmented copy)

Reading cam_on_leaf: if the heatmap were spread evenly, the share on the leaf would
equal the leaf's area share. "on_leaf_share" well above "leaf_area_share" means the
model attends to the leaf; close to or below it means it also uses the background.
"""
import argparse
import csv
import random
import textwrap
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift import data  # noqa: E402
from plantshift.classes import CLASS_NAMES, short_name  # noqa: E402
from plantshift.gradcam import GradCAM  # noqa: E402
from plantshift.model import load_checkpoint  # noqa: E402
from plantshift.utils import DATA_ROOT, OUTPUT_ROOT, get_device, save_json  # noqa: E402

MEAN = torch.tensor(data.IMAGENET_MEAN).view(3, 1, 1)
STD = torch.tensor(data.IMAGENET_STD).view(3, 1, 1)


def load_batch(paths):
    tf = data.eval_transform()
    return torch.stack([tf(Image.open(DATA_ROOT / p).convert("RGB")) for p in paths])


def to_image(t):
    return (t.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def leaf_mask(seg_path):
    """Leaf pixels of a PlantVillage segmented image (background is black), at 224x224."""
    img = Image.open(DATA_ROOT / seg_path).convert("L").resize((data.IMG_SIZE, data.IMG_SIZE))
    return np.asarray(img) > 20


def run_cam(cam, paths, device, batch_size=32):
    heatmaps, preds, confs = [], [], []
    for i in range(0, len(paths), batch_size):
        x = load_batch(paths[i:i + batch_size]).to(device)
        h, p, pr = cam(x)
        heatmaps.append(h.cpu())
        preds.append(p.cpu())
        confs.append(pr.max(1)[0].cpu())
    return torch.cat(heatmaps).numpy(), torch.cat(preds).numpy(), torch.cat(confs).numpy()


def example_figure(cam, rows, device, title, path):
    """rows: list of (row_title, [(img_path, true_label), ...]); each example = image + overlay."""
    n_cols = max(len(items) for _, items in rows)
    fig, axes = plt.subplots(2 * len(rows), n_cols, figsize=(2.3 * n_cols, 2.6 * 2 * len(rows)),
                             squeeze=False)
    for r, (row_title, items) in enumerate(rows):
        paths = [p for p, _ in items]
        heat, preds, confs = run_cam(cam, paths, device)
        imgs = load_batch(paths)
        for c in range(n_cols):
            top, bottom = axes[2 * r, c], axes[2 * r + 1, c]
            top.axis("off")
            bottom.axis("off")
            if c >= len(items):
                continue
            img = to_image(imgs[c])
            top.imshow(img)
            bottom.imshow(img)
            bottom.imshow(heat[c], cmap="jet", alpha=0.45)
            true_name = short_name(CLASS_NAMES[items[c][1]])
            pred_name = short_name(CLASS_NAMES[preds[c]])
            colour = "green" if preds[c] == items[c][1] else "red"
            top.set_title(textwrap.fill(f"true: {true_name}", 30), fontsize=7)
            bottom.set_title(textwrap.fill(f"pred: {pred_name} ({confs[c]:.2f})", 30), fontsize=7, color=colour)
        axes[2 * r, 0].text(-0.15, 0.5, row_title, transform=axes[2 * r, 0].transAxes,
                            rotation=90, va="center", ha="right", fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pick(rows, n, rng):
    """Up to n rows, preferring different true classes."""
    rng.shuffle(rows)
    chosen, used = [], set()
    for r in rows:
        if r["label"] not in used:
            chosen.append(r)
            used.add(r["label"])
        if len(chosen) == n:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=8, help="examples per row in the figures")
    ap.add_argument("--n-score", type=int, default=1000,
                    help="PlantVillage test images used for the on-leaf score")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    run_dir = OUTPUT_ROOT / "runs" / args.run
    out_dir = run_dir / "gradcam"
    out_dir.mkdir(exist_ok=True)
    model, _ = load_checkpoint(run_dir / "model.pt", device)
    cam = GradCAM(model)
    rng = random.Random(args.seed)

    # 1. Field images, using the predictions saved by train.py.
    with open(run_dir / "predictions_plantdoc_test.csv", newline="") as f:
        preds = list(csv.DictReader(f))
    correct = pick([r for r in preds if r["label"] == r["pred"]], args.n, rng)
    wrong = pick([r for r in preds if r["label"] != r["pred"]], args.n, rng)
    example_figure(cam, [("correct", [(r["path"], int(r["label"])) for r in correct]),
                         ("wrong", [(r["path"], int(r["label"])) for r in wrong])],
                   device, f"{args.run}: Grad-CAM on PlantDoc (field)", out_dir / "plantdoc_examples.png")

    # 2. Lab images (colour version).
    pv_rows = [r for r in data.read_csv(data.SPLIT_DIR / "plantvillage.csv") if r["split"] == "test"]
    pv_pick = pick(list(pv_rows), args.n, rng)
    example_figure(cam, [("PlantVillage", [(r["path_color"], int(r["label"])) for r in pv_pick])],
                   device, f"{args.run}: Grad-CAM on PlantVillage (lab)", out_dir / "plantvillage_examples.png")

    # 3. How much of the heatmap lies on the leaf?
    # Fresh RNG so every run is scored on exactly the same images.
    score_rows = random.Random(args.seed).sample(pv_rows, min(args.n_score, len(pv_rows)))
    heat, p, _ = run_cam(cam, [r["path_color"] for r in score_rows], device)
    # Control: a fixed Gaussian blob in the image centre. If the model's maps score
    # no higher than this, "on the leaf" may just mean "in the middle".
    yy, xx = np.mgrid[0:heat.shape[1], 0:heat.shape[2]] / (heat.shape[1] - 1) - 0.5
    centre = np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.2 ** 2))
    on_leaf, leaf_area, peak_on_leaf, centre_on_leaf = [], [], [], []
    for h, r in zip(heat, score_rows):
        m = leaf_mask(r["path_segmented"])
        on_leaf.append(float((h * m).sum() / (h.sum() + 1e-8)))
        centre_on_leaf.append(float((centre * m).sum() / centre.sum()))
        leaf_area.append(float(m.mean()))
        peak_on_leaf.append(bool(m.flat[h.argmax()]))
    result = {
        "run": args.run,
        "n_images": len(score_rows),
        "on_leaf_share": float(np.mean(on_leaf)),
        "leaf_area_share": float(np.mean(leaf_area)),
        "peak_on_leaf_rate": float(np.mean(peak_on_leaf)),
        "centre_prior_on_leaf_share": float(np.mean(centre_on_leaf)),
        "accuracy_on_these": float(np.mean(p == np.array([int(r["label"]) for r in score_rows]))),
    }
    save_json(result, out_dir / "cam_on_leaf.json")
    print(result)
    print(f"figures in {out_dir}")


if __name__ == "__main__":
    main()
