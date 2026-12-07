"""Figure for the report: what the two datasets look like.

One row per class. Columns: PlantVillage colour / grayscale / segmented (the same
leaf), a PlantDoc field photo, and one leaf crop cut from that photo (Experiment 4).

  python scripts/plot_dataset_examples.py      # -> outputs/figures/fig0_datasets.png
"""
import random
import sys
from pathlib import Path

import matplotlib
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.classes import CLASS_TO_IDX, short_name  # noqa: E402
from plantshift.data import read_csv  # noqa: E402
from plantshift.utils import DATA_ROOT, OUTPUT_ROOT, SPLIT_DIR  # noqa: E402

CLASSES = ["Tomato___Early_blight", "Apple___Apple_scab", "Corn_(maize)___Common_rust_", "Grape___Black_rot"]
COLUMNS = ["colour", "grayscale", "segmented", "field photo", "leaf crop"]
GROUPS = [("PlantVillage (lab, training)", 0, 2), ("PlantDoc (field, test)", 3, 4)]


def square(path, size=256):
    img = Image.open(DATA_ROOT / path).convert("RGB")
    return ImageOps.fit(img, (size, size))


def main(seed=0):
    rng = random.Random(seed)
    pv = [r for r in read_csv(SPLIT_DIR / "plantvillage.csv") if r["split"] == "test"]
    crops = [r for r in read_csv(SPLIT_DIR / "plantdoc_crops.csv")
             if r["single_class_image"] == "True" and int(r["n_boxes_in_image"]) >= 2
             and 0.05 <= float(r["box_area_frac"]) <= 0.4]

    fig, axes = plt.subplots(len(CLASSES), len(COLUMNS), figsize=(2.0 * len(COLUMNS), 2.0 * len(CLASSES)))
    for i, cls in enumerate(CLASSES):
        leaf = rng.choice([r for r in pv if r["class_name"] == cls])
        crop = rng.choice([r for r in crops if int(r["label"]) == CLASS_TO_IDX[cls]])
        paths = [leaf["path_color"], leaf["path_grayscale"], leaf["path_segmented"],
                 crop["image_path"], crop["crop_path"]]
        for j, p in enumerate(paths):
            ax = axes[i, j]
            ax.imshow(square(p))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(COLUMNS[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(short_name(cls).replace(": ", ":\n"), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.6)
    fig.subplots_adjust(wspace=0.08)
    # group headers over the columns of each dataset, and a divider between the two
    for name, a, b in GROUPS:
        left, right = axes[0, a].get_position().x0, axes[0, b].get_position().x1
        fig.text((left + right) / 2, 0.975, name, ha="center", va="center", fontsize=11, weight="bold")
        fig.add_artist(plt.Line2D([left, right], [0.955, 0.955], color="black", lw=0.8))
    x = (axes[0, 2].get_position().x1 + axes[0, 3].get_position().x0) / 2
    fig.add_artist(plt.Line2D([x, x], [0.01, 0.99], color="gray", lw=1.2, ls="--"))
    out = OUTPUT_ROOT / "figures" / "fig0_datasets.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
