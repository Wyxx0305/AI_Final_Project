"""Experiment 4: is the field gap about framing or about the leaves themselves?

PlantDoc photos often show many leaves, fruit, soil and hands, while every
PlantVillage image is one centred leaf. The PlantDoc object-detection release
has a bounding box for each leaf, so on the SAME photos we compare
  whole image  (what all other experiments test on)
  leaf crops   (each box cut out with a 10% margin -> one leaf, like PlantVillage)
Only the framing changes, so the accuracy difference is the cost of framing.

Images that are near-duplicates of the few-shot pool (perceptual hash, <= 6 bits)
are left out, so fine-tuned models are not tested on photos they trained on.

  python scripts/leaf_crops.py prepare            # crop boxes -> data/PlantDoc-crops/
  python scripts/leaf_crops.py evaluate --runs baseline_color_s0 strong_aug_s0 ...

Data: https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset (TRAIN/, TEST/,
one Pascal-VOC .xml per image).
"""
import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_duplicates import hamming, hash_all  # noqa: E402
from plantshift import data  # noqa: E402
from plantshift.classes import CLASS_TO_IDX, PLANTDOC_TO_PLANTVILLAGE  # noqa: E402
from plantshift.engine import predict  # noqa: E402
from plantshift.model import load_checkpoint, norm_stats  # noqa: E402
from plantshift.utils import DATA_ROOT, OUTPUT_ROOT, SPLIT_DIR, get_device, save_json  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
DET_ROOT = DATA_ROOT / "PlantDoc-Object-Detection-Dataset"
CROP_ROOT = DATA_ROOT / "PlantDoc-crops"
CROP_CSV = SPLIT_DIR / "plantdoc_crops.csv"
MARGIN = 0.10
MIN_SIDE = 32  # boxes smaller than this (in pixels) are skipped


def parse_boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    for obj in root.iter("object"):
        name = obj.findtext("name", "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        box = [int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
        yield name, box


def prepare(args):
    if not DET_ROOT.is_dir():
        sys.exit(f"Missing {DET_ROOT}: clone the detection dataset into data/ first.")

    # 1. Read every annotated image and its boxes (shared classes only).
    images = []  # (rel image path, [(label, box), ...])
    skipped = Counter()
    for folder in ("TRAIN", "TEST"):
        for xml_path in sorted((DET_ROOT / folder).glob("*.xml")):
            img_path = next((xml_path.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png", ".JPG")
                             if xml_path.with_suffix(ext).exists()), None)
            if img_path is None:
                skipped["no image file"] += 1
                continue
            boxes = []
            for name, box in parse_boxes(xml_path):
                pv = PLANTDOC_TO_PLANTVILLAGE.get(name)
                if pv is None:
                    skipped[f"class not shared: {name}"] += 1
                    continue
                boxes.append((CLASS_TO_IDX[pv], box))
            if boxes:
                images.append((img_path.relative_to(DATA_ROOT).as_posix(), boxes))

    # 2. Drop images that match the few-shot pool (fine-tuned models saw those).
    pool = [r["path"] for r in data.read_csv(SPLIT_DIR / "plantdoc.csv") if r["split"] == "fewshot"]
    h_img = hash_all([p for p, _ in images], args.workers)
    h_pool = hash_all(pool, args.workers)
    near_pool = hamming(h_img, h_pool).min(1) <= 6
    print(f"{len(images)} annotated images, {int(near_pool.sum())} dropped as near-duplicates of the few-shot pool")

    # 3. Cut out each box with a margin.
    CROP_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for img_id, ((rel, boxes), drop) in enumerate(zip(images, near_pool)):
        if drop:
            continue
        try:
            img = Image.open(DATA_ROOT / rel).convert("RGB")
        except Exception:
            skipped["unreadable image"] += 1
            continue
        W, H = img.size
        labels = {lab for lab, _ in boxes}
        for b, (label, (x0, y0, x1, y1)) in enumerate(boxes):
            x0, x1 = sorted((max(0, x0), min(W, x1)))
            y0, y1 = sorted((max(0, y0), min(H, y1)))
            if min(x1 - x0, y1 - y0) < MIN_SIDE:
                skipped["box too small"] += 1
                continue
            mx, my = MARGIN * (x1 - x0), MARGIN * (y1 - y0)
            crop = img.crop((int(max(0, x0 - mx)), int(max(0, y0 - my)),
                             int(min(W, x1 + mx)), int(min(H, y1 + my))))
            out = CROP_ROOT / f"{img_id:05d}_{b:02d}.jpg"
            crop.save(out, quality=95)
            rows.append({
                "crop_path": out.relative_to(DATA_ROOT).as_posix(),
                "image_path": rel,
                "image_id": img_id,
                "label": label,
                "single_class_image": len(labels) == 1,
                "n_boxes_in_image": len(boxes),
                "box_area_frac": round((x1 - x0) * (y1 - y0) / (W * H), 4),
            })

    with open(CROP_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_img = len({r["image_id"] for r in rows})
    print(f"wrote {len(rows)} leaf crops from {n_img} images -> {CROP_CSV}")
    for k, v in skipped.most_common():
        print(f"  skipped {v:5d} x {k}")


def evaluate(args):
    rows = data.read_csv(CROP_CSV)
    device = get_device()
    crop_items = [(r["crop_path"], int(r["label"])) for r in rows]

    # Whole images with a single disease class, so the image has one true label.
    whole = {}
    for r in rows:
        if r["single_class_image"] == "True":
            whole[r["image_path"]] = int(r["label"])
    whole_items = sorted(whole.items())

    results = {}
    for run in args.runs:
        model, ckpt = load_checkpoint(OUTPUT_ROOT / "runs" / run / "model.pt", device)
        tf = data.eval_transform(norm=norm_stats(ckpt["arch"]))
        yc, pc, probs_c = predict(model, data.make_loader(crop_items, tf, 64, False, args.workers), device)
        yw, pw, _ = predict(model, data.make_loader(whole_items, tf, 64, False, args.workers), device)

        # Paired comparison on single-class images: whole image vs its crops,
        # and vs averaging the crop probabilities into one image-level prediction.
        img_of_crop = [r["image_path"] for r in rows]
        by_img = defaultdict(list)
        for i, p in enumerate(img_of_crop):
            if p in whole:
                by_img[p].append(i)
        whole_pred = dict(zip([p for p, _ in whole_items], pw))
        crop_correct, avg_correct, whole_correct = [], [], []
        per_photo = []  # one row per photo, for photo-level (paired) statistics
        for p, idx in by_img.items():
            label = whole[p]
            whole_correct.append(whole_pred[p] == label)
            crop_correct.extend(pc[i] == label for i in idx)
            avg_correct.append(probs_c[idx].mean(0).argmax() == label)
            per_photo.append({"image_path": p, "label": label, "n_crops": len(idx),
                              "whole_correct": int(whole_correct[-1]),
                              "crop_frac_correct": round(float(np.mean([pc[i] == label for i in idx])), 4),
                              "avg_correct": int(avg_correct[-1])})
        with open(OUTPUT_ROOT / "runs" / run / "leaf_crops_per_photo.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_photo[0]))
            w.writeheader()
            w.writerows(per_photo)
        one_box = [r for r in per_photo if r["n_crops"] == 1]

        res = {
            "n_images": len(by_img),
            "n_crops": len(crop_correct),
            "whole_image_acc": float(np.mean(whole_correct)),
            "single_crop_acc": float(np.mean(crop_correct)),
            "crops_averaged_acc": float(np.mean(avg_correct)),
            "all_crops_acc": float(np.mean(yc == pc)),
            # Every photo counts once (single_crop_acc gives photos with many boxes more weight).
            "single_crop_acc_per_photo": float(np.mean([r["crop_frac_correct"] for r in per_photo])),
            # Photos with exactly one box: whole photo vs its one crop, nothing else differs.
            "n_one_box_images": len(one_box),
            "one_box_whole_acc": float(np.mean([r["whole_correct"] for r in one_box])),
            "one_box_crop_acc": float(np.mean([r["crop_frac_correct"] for r in one_box])),
        }
        results[run] = res
        save_json(res, OUTPUT_ROOT / "runs" / run / "leaf_crops.json")
        print(f"{run:32s} whole {res['whole_image_acc']:.3f} | one crop {res['single_crop_acc']:.3f} | "
              f"crops averaged {res['crops_averaged_acc']:.3f}  (images {res['n_images']}, crops {res['n_crops']})")
    save_json(results, OUTPUT_ROOT / args.summary)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("evaluate")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--summary", default="leaf_crops_summary.json",
                   help="file under outputs/ for the combined results (it is overwritten, "
                        "so give other runs their own file)")
    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else evaluate(args)


if __name__ == "__main__":
    main()
