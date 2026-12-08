"""Train a classifier, then evaluate it on PlantVillage test (lab) and PlantDoc test (field).

Two kinds of runs:

  1. Train on PlantVillage (lab images):
       python scripts/train.py --name baseline_color --variant color
       python scripts/train.py --name segmented --variant segmented
       python scripts/train.py --name strong_aug --variant color --aug strong

  2. Fine-tune a PlantVillage model on k labelled field images per class:
       python scripts/train.py --name fewshot_k10 --init outputs/runs/baseline_color/model.pt \
           --fewshot 10 --epochs 15 --lr 1e-4

Everything a run produces goes to outputs/runs/<name>/.
"""
import argparse
import csv
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift import data  # noqa: E402
from plantshift.classes import CLASS_NAMES  # noqa: E402
from plantshift.engine import compute_metrics, predict, train_one_epoch  # noqa: E402
from plantshift.model import (ARCHS, build_model, head_prefix, load_checkpoint,  # noqa: E402
                              norm_stats, save_checkpoint)
from plantshift.utils import OUTPUT_ROOT, get_device, save_json, set_seed  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run folder name under outputs/runs/")
    ap.add_argument("--arch", default="resnet18", choices=ARCHS)
    ap.add_argument("--variant", default="color", choices=data.PV_VARIANTS,
                    help="which PlantVillage version to train on")
    ap.add_argument("--aug", default="basic", choices=["basic", "strong"])
    ap.add_argument("--init", type=Path, help="start from this checkpoint instead of ImageNet")
    ap.add_argument("--fewshot", type=int, help="train on k PlantDoc images per class instead")
    ap.add_argument("--freeze-backbone", action="store_true", help="only train the last layer")
    ap.add_argument("--bn-eval", action="store_true",
                    help="keep BatchNorm statistics fixed while training (with --freeze-backbone: linear probe)")
    ap.add_argument("--pv-split", default="image", choices=["image", "leaf"],
                    help="PlantVillage split: by image (default) or by physical leaf")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-per-class", type=int,
                    help="cap PlantVillage training images per class (quick tests)")
    return ap.parse_args()


def pv_split_file(args):
    return "plantvillage_leaf.csv" if args.pv_split == "leaf" else "plantvillage.csv"


def cap_per_class(items, k, seed):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(items), generator=g).tolist()
    counts, kept = Counter(), []
    for i in order:
        label = items[i][1]
        if counts[label] < k:
            counts[label] += 1
            kept.append(items[i])
    return kept


def evaluate_and_save(model, items, tag, run_dir, device, args, norm):
    loader = data.make_loader(items, data.eval_transform(norm=norm), args.batch_size, False, args.workers)
    y_true, y_pred, probs = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_pred)
    save_json(metrics, run_dir / f"metrics_{tag}.json")
    with open(run_dir / f"predictions_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "pred", "confidence"])
        for (path, _), t, p, pr in zip(items, y_true, y_pred, probs):
            w.writerow([path, int(t), int(p), f"{pr[p]:.4f}"])
    print(f"[{tag}] n={metrics['n']} acc={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f}")
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    run_dir = OUTPUT_ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    # TensorBoard: `tensorboard --logdir outputs/runs` shows every run side by side.
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    print(f"device={device} run_dir={run_dir}")

    # ----- data -----
    if args.fewshot:
        train_items = data.plantdoc_items("fewshot", shots=args.fewshot, seed=args.seed)
        val_items = None  # too little field data for a validation set: fixed epochs
    else:
        train_items = data.plantvillage_items("train", args.variant, pv_split_file(args))
        val_items = data.plantvillage_items("val", args.variant, pv_split_file(args))
        if args.max_per_class:
            train_items = cap_per_class(train_items, args.max_per_class, args.seed)
    print(f"train images: {len(train_items)}")

    # ----- model -----
    if args.init:
        model, ckpt = load_checkpoint(args.init, device)
        arch = ckpt["arch"]
    else:
        model = build_model(args.arch).to(device)
        arch = args.arch
    if args.freeze_backbone:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(head_prefix(arch))
    # Inputs are normalised with the statistics the backbone was pre-trained with.
    # (Built after the model now, because the model decides them; building a
    # DataLoader draws no random numbers, so ResNet-18 runs are unaffected.)
    norm = norm_stats(arch)
    train_loader = data.make_loader(train_items, data.train_transform(args.aug, norm=norm),
                                    args.batch_size, True, args.workers)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    # Linear warm-up for the first 10% of steps, then cosine decay to 0.
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, int(0.1 * total_steps))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # ----- train -----
    save_json({**vars(args), "arch": arch, "init": str(args.init) if args.init else None,
               "device": str(device), "n_train": len(train_items)}, run_dir / "config.json")
    history, best_val = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        log = {"epoch": epoch, **train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch,
                                                    writer=writer, bn_eval=args.bn_eval)}
        if val_items:
            val_loader = data.make_loader(val_items, data.eval_transform(norm=norm), args.batch_size, False, args.workers)
            y, p, _ = predict(model, val_loader, device)
            log["val_acc"] = float((y == p).mean())
            if log["val_acc"] > best_val:
                best_val = log["val_acc"]
                save_checkpoint(model, arch, run_dir / "model.pt", {"epoch": epoch})
        log["seconds"] = round(time.time() - t0, 1)
        step = epoch * len(train_loader)
        writer.add_scalar("epoch/train_loss", log["train_loss"], step)
        writer.add_scalar("epoch/train_acc", log["train_acc"], step)
        if "val_acc" in log:
            writer.add_scalar("epoch/val_acc_plantvillage", log["val_acc"], step)
        history.append(log)
        print(log, flush=True)
        save_json(history, run_dir / "history.json")
    if not val_items:
        save_checkpoint(model, arch, run_dir / "model.pt", {"epoch": args.epochs})

    # ----- evaluate the saved (best) model on lab and field test sets -----
    model, _ = load_checkpoint(run_dir / "model.pt", device)
    results = {
        "plantvillage_test": evaluate_and_save(
            model, data.plantvillage_items("test", args.variant, pv_split_file(args)), "plantvillage_test", run_dir, device,
            args, norm),
        "plantdoc_test": evaluate_and_save(
            model, data.plantdoc_items("test"), "plantdoc_test", run_dir, device, args, norm),
    }
    summary = {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in results.items()}
    save_json({"name": args.name, "classes": CLASS_NAMES, **summary}, run_dir / "summary.json")
    for split, m in summary.items():
        writer.add_scalar(f"test/{split}_acc", m["accuracy"], 0)
        writer.add_scalar(f"test/{split}_macro_f1", m["macro_f1"], 0)
    writer.add_text("config", "  \n".join(f"{k}: {v}" for k, v in vars(args).items()))
    writer.close()


if __name__ == "__main__":
    main()
