# Larger backbones vs ResNet-18 (field = PlantDoc test, 2,024 photos; %, mean ± std over 3 seeds)

## Trained on PlantVillage colour images (Experiment 1)

| Backbone | Params | Pre-training | lr | Lab test | Field test | Field macro-F1 | Species only | Field vs ResNet-18 (95% CI) |
|---|---|---|---|---|---|---|---|---|
| ResNet-18 | 11M | ImageNet-1k, supervised | 3e-4 | 99.6 ± 0.0 | 18.5 ± 1.1 | 14.5 ± 0.7 | 39.1 ± 0.6 | – |
| ResNet-50 | 24M | ImageNet-1k, supervised | 3e-4 | 99.5 ± 0.1 | 23.9 ± 1.2 | 20.3 ± 0.8 | 47.6 ± 0.6 | +5.4 [+4.1, +6.6] * |
| ConvNeXt-T | 28M | ImageNet-1k, supervised | 3e-4 | 99.8 ± 0.1 | 26.4 ± 1.0 | 22.8 ± 0.8 | 47.3 ± 1.9 | +7.9 [+6.6, +9.2] * |
| ViT-B/16 | 86M | ImageNet-1k, supervised | 3e-4 | 99.6 ± 0.0 | 17.9 ± 0.4 | 13.9 ± 0.5 | 38.3 ± 0.5 | -0.6 [-1.9, +0.5] |
| DINOv2 ViT-B/14 | 86M | LVD-142M, self-supervised | 1e-4 | 99.6 ± 0.1 | 21.7 ± 0.7 | 17.6 ± 0.7 | 42.5 ± 0.5 | +3.2 [+1.9, +4.4] * |
| CLIP ViT-B/16 | 86M | 400M image-text pairs | 1e-4 | 99.6 ± 0.1 | 19.4 ± 1.1 | 15.5 ± 1.1 | 41.0 ± 1.1 | +0.9 [-0.3, +2.1] |

## Frozen backbone trained on PlantVillage (last layer only) vs full fine-tuning

| Backbone | Lab test | Field test | Field macro-F1 | One leaf crop (per photo) | Field: frozen - full fine-tuning (95% CI) |
|---|---|---|---|---|---|
| ResNet-18 | 94.5 ± 0.1 | 16.6 ± 0.5 | 12.0 ± 0.5 | 19.9 ± 0.3 | -2.0 [-3.4, -0.5] * |
| ResNet-50 | 94.5 ± 0.0 | 23.7 ± 0.1 | 19.5 ± 0.1 | 25.0 ± 0.4 | -0.2 [-2.1, +1.7] |
| ConvNeXt-T | 97.6 ± 0.1 | 31.1 ± 0.2 | 25.7 ± 0.1 | 30.9 ± 0.1 | +4.7 [+2.9, +6.6] * |
| ViT-B/16 | 97.7 ± 0.0 | 27.8 ± 0.4 | 22.7 ± 0.3 | 31.3 ± 0.5 | +9.9 [+8.1, +11.8] * |
| DINOv2 ViT-B/14 | 98.4 ± 0.1 | 50.5 ± 0.7 | 45.5 ± 0.7 | 51.8 ± 1.0 | +28.8 [+26.6, +31.0] * |
| CLIP ViT-B/16 | 95.9 ± 0.2 | 35.6 ± 0.1 | 31.0 ± 0.2 | 34.7 ± 0.1 | +16.3 [+14.4, +18.2] * |

## Whole photo vs leaf crops, PlantVillage-trained models (Experiment 3)

| Backbone | Whole photo | One leaf crop (per photo) | All crops averaged |
|---|---|---|---|
| ResNet-18 | 18.6 ± 1.0 | 24.9 ± 0.8 | 25.4 ± 0.9 |
| ResNet-50 | 23.9 ± 1.3 | 30.5 ± 1.5 | 31.2 ± 1.9 |
| ConvNeXt-T | 26.5 ± 1.0 | 33.2 ± 1.7 | 33.9 ± 1.7 |
| ViT-B/16 | 17.9 ± 0.4 | 21.6 ± 0.7 | 22.4 ± 0.5 |
| DINOv2 ViT-B/14 | 21.7 ± 0.6 | 27.0 ± 0.2 | 28.3 ± 0.4 |
| CLIP ViT-B/16 | 19.4 ± 1.0 | 23.7 ± 1.3 | 24.3 ± 0.9 |

## Few-shot from pre-trained weights, all layers fine-tuned (Experiment 4)

| Backbone | k=5 | k=10 | k=20 | k=20 vs ResNet-18 (95% CI) |
|---|---|---|---|---|
| ResNet-18 | 34.7 ± 0.5 | 43.6 ± 0.5 | 52.9 ± 1.1 | – |
| ResNet-50 | 38.8 ± 1.0 | 48.8 ± 1.0 | 56.9 ± 1.0 | +4.1 [+2.7, +5.4] * |
| ConvNeXt-T | 43.8 ± 0.6 | 54.8 ± 0.5 | 64.0 ± 0.3 | +11.1 [+9.6, +12.6] * |
| ViT-B/16 | 42.0 ± 2.3 | 51.1 ± 0.5 | 59.6 ± 0.4 | +6.7 [+5.2, +8.2] * |
| DINOv2 ViT-B/14 | 46.0 ± 3.4 | 56.1 ± 0.7 | 63.6 ± 1.4 | +10.7 [+9.1, +12.3] * |
| CLIP ViT-B/16 | 41.2 ± 2.2 | 50.0 ± 1.1 | 58.8 ± 0.7 | +5.9 [+4.3, +7.5] * |

## Few-shot from pre-trained weights, linear probe (frozen backbone) (Experiment 4)

| Backbone | k=5 | k=10 | k=20 | k=20 vs ResNet-18 (95% CI) |
|---|---|---|---|---|
| ResNet-18 | 30.0 ± 1.1 | 39.4 ± 1.6 | 46.5 ± 0.6 | – |
| ResNet-50 | 33.5 ± 1.0 | 41.2 ± 1.2 | 48.7 ± 0.4 | +2.2 [+0.1, +4.1] * |
| ConvNeXt-T | 39.9 ± 2.0 | 49.6 ± 0.2 | 56.9 ± 0.5 | +10.3 [+8.3, +12.3] * |
| ViT-B/16 | 35.1 ± 1.8 | 42.8 ± 1.1 | 50.1 ± 0.1 | +3.5 [+1.5, +5.6] * |
| DINOv2 ViT-B/14 | 59.8 ± 1.0 | 64.6 ± 0.7 | 67.8 ± 0.3 | +21.3 [+18.9, +23.5] * |
| CLIP ViT-B/16 | 44.8 ± 2.0 | 52.6 ± 0.6 | 59.7 ± 0.1 | +13.2 [+11.1, +15.3] * |

* = 95% interval excludes 0. ResNet-18 rows are the existing runs (baseline_color, fs_imagenet_full_k*, fs_imagenet_headbn_k*).
