"""Backbones with a new head for the 27 shared classes.

torchvision, supervised on ImageNet-1k:
  resnet18, resnet50, convnext_tiny, vit_b_16
timm, weights from the Hugging Face hub (ViT-B size, like vit_b_16):
  dinov2_vitb14  DINOv2 ViT-B/14, self-supervised on LVD-142M; run at 224x224 (16x16 patches)
  clip_vitb16    image tower of OpenAI CLIP ViT-B/16 (image-text contrastive pre-training)
"""
import torch
import torch.nn as nn
from torchvision import models

from .classes import NUM_CLASSES
from .data import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

ARCHS = ("resnet18", "resnet50", "convnext_tiny", "vit_b_16", "dinov2_vitb14", "clip_vitb16")
TIMM_NAMES = {
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "clip_vitb16": "vit_base_patch16_clip_224.openai",
}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def norm_stats(arch: str):
    """(mean, std) the backbone was pre-trained with; inputs are normalised with these."""
    return (CLIP_MEAN, CLIP_STD) if arch == "clip_vitb16" else (IMAGENET_MEAN, IMAGENET_STD)


def head_prefix(arch: str) -> str:
    """Parameter-name prefix of the new 27-class layer (the only part trained with --freeze-backbone)."""
    return {"resnet18": "fc.", "resnet50": "fc.", "convnext_tiny": "classifier.2.",
            "vit_b_16": "heads.head."}.get(arch, "head.")


def build_model(arch: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Pre-trained backbone with a new head for the 27 shared classes."""
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    elif arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    elif arch == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    elif arch in TIMM_NAMES:
        import timm  # only needed for these two backbones
        # num_classes=27 replaces the pre-trained head with a new linear layer.
        model = timm.create_model(TIMM_NAMES[arch], pretrained=pretrained,
                                  num_classes=NUM_CLASSES, img_size=IMG_SIZE)
    else:
        raise ValueError(f"unknown arch: {arch}")
    return model


def save_checkpoint(model, arch, path, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state_dict": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
