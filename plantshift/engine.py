"""Training loop, prediction and metrics shared by all scripts."""
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .classes import NUM_CLASSES


def train_one_epoch(model, loader, optimizer, scheduler, device, epoch, log_every=50, writer=None,
                    bn_eval=False):
    """writer: optional TensorBoard SummaryWriter; per-batch loss/acc/lr are logged to it.
    bn_eval: keep BatchNorm layers in eval mode, so their running statistics do not
    adapt to the training data (a true linear probe when the backbone is frozen).
    Every module with no trainable parameter (the frozen backbone, and parameter-free
    layers such as dropout / stochastic depth) is put in eval mode too. For ResNet this
    is the same as the BatchNorm rule; for ConvNeXt / ViT it also switches off their
    stochastic depth and dropout, so the frozen backbone is a fixed feature extractor."""
    model.train()
    if bn_eval:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        for name, m in model.named_modules():
            if name and not any(p.requires_grad for p in m.parameters()):
                m.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0
    start = time.time()
    for step, (x, y, _) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        batch_correct = (logits.argmax(1) == y).sum().item()
        total_loss += loss.item() * y.size(0)
        correct += batch_correct
        seen += y.size(0)
        if writer is not None and step % 10 == 0:
            global_step = (epoch - 1) * len(loader) + step
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/acc", batch_correct / y.size(0), global_step)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)
        if log_every and step % log_every == 0:
            print(f"  epoch {epoch} step {step}/{len(loader)} "
                  f"loss {total_loss / seen:.4f} acc {correct / seen:.4f} "
                  f"({time.time() - start:.0f}s)", flush=True)
    return {"train_loss": total_loss / seen, "train_acc": correct / seen}


@torch.no_grad()
def predict(model, loader, device):
    """Returns (true labels, predicted labels, softmax probabilities)."""
    model.eval()
    ys, probs = [], []
    for x, y, _ in loader:
        p = torch.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu())
        ys.append(y)
    probs = torch.cat(probs).numpy()
    y_true = torch.cat(ys).numpy()
    return y_true, probs.argmax(1), probs


def compute_metrics(y_true, y_pred):
    labels = np.arange(NUM_CLASSES)
    present = np.unique(y_true)  # macro-F1 over classes that appear in this test set
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
