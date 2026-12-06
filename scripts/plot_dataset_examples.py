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
COLUMNS = ["PlantVillage\ncolour", "PlantVillage\ngrayscale", "PlantVillage\nsegmented",
           "PlantDoc\nfield photo", "PlantDoc\nleaf crop"]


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
    fig.tight_layout()
    out = OUTPUT_ROOT / "figures" / "fig0_datasets.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
