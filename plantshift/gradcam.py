"""Grad-CAM (Selvaraju et al., 2017) for the ResNet models in this project.

The heatmap for class c is ReLU(sum_k w_k * A_k), where A_k are the feature maps
of the last conv block (layer4, 7x7 for a 224x224 input) and w_k is the mean over
spatial positions of d(logit_c)/d(A_k).
"""
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        layer = target_layer if target_layer is not None else model.layer4
        self._acts = None
        self._grads = None
        layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self._acts = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grads = grad

    def __call__(self, x, class_idx=None):
        """x: (B,3,H,W) normalised batch. class_idx: (B,) target classes, default = predicted.
        Returns heatmaps (B,H,W) scaled to [0,1] per image, predictions and softmax probs."""
        x = x.requires_grad_(False)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(1)
        if class_idx is None:
            class_idx = preds
        self.model.zero_grad(set_to_none=True)
        # Each sample's selected logit only depends on that sample (eval mode),
        # so one backward pass of the sum gives every sample its own gradient.
        logits.gather(1, class_idx.view(-1, 1)).sum().backward()

        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # (B,K,1,1)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))  # (B,1,h,w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1)[0].view(-1, 1, 1), flat.max(1)[0].view(-1, 1, 1)
        cam = (cam - lo) / (hi - lo + 1e-8)
        return cam.detach(), preds.detach(), probs.detach()
