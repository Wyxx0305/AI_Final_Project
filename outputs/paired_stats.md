# Paired comparisons (field test, mean over 3 seeds, %)

Difference = A - B; 95% bootstrap interval over photos. * = interval excludes 0.

| A | B | acc A | acc B | A - B | 95% CI |
|---|---|---|---|---|---|
| segmented | baseline_color | 19.4 | 18.5 | +0.8 | [-0.4, +2.1] |
| strong_aug | baseline_color | 19.8 | 18.5 | +1.3 | [+0.0, +2.5] * |
| baseline_color_leafsplit | baseline_color | 17.4 | 18.5 | -1.2 | [-2.1, -0.2] * |
| fs_baseline_color_full-lr3e-4_k5 | fs_imagenet_full_k5 | 36.2 | 34.7 | +1.6 | [+0.1, +3.0] * |
| fs_strong_aug_full-lr3e-4_k5 | fs_imagenet_full_k5 | 38.4 | 34.7 | +3.8 | [+2.3, +5.2] * |
| fs_baseline_color_full-lr3e-4_k10 | fs_imagenet_full_k10 | 44.2 | 43.6 | +0.5 | [-1.0, +2.0] |
| fs_strong_aug_full-lr3e-4_k10 | fs_imagenet_full_k10 | 44.0 | 43.6 | +0.4 | [-1.1, +1.9] |
| fs_baseline_color_full-lr3e-4_k20 | fs_imagenet_full_k20 | 51.0 | 52.9 | -1.8 | [-3.3, -0.4] * |
| fs_strong_aug_full-lr3e-4_k20 | fs_imagenet_full_k20 | 51.6 | 52.9 | -1.3 | [-2.8, +0.2] |
| fs_baseline_color_headbn_k5 | fs_imagenet_headbn_k5 | 30.5 | 30.0 | +0.5 | [-1.4, +2.4] |
| fs_baseline_color_headbn_k10 | fs_imagenet_headbn_k10 | 34.4 | 39.4 | -5.0 | [-6.9, -3.2] * |
| fs_baseline_color_headbn_k20 | fs_imagenet_headbn_k20 | 38.1 | 46.5 | -8.5 | [-10.7, -6.3] * |
| fs_baseline_color_head_k5 | fs_baseline_color_headbn_k5 | 28.7 | 30.5 | -1.8 | [-3.0, -0.6] * |
| fs_baseline_color_head_k10 | fs_baseline_color_headbn_k10 | 33.1 | 34.4 | -1.4 | [-2.6, -0.1] * |
| fs_baseline_color_head_k20 | fs_baseline_color_headbn_k20 | 37.3 | 38.1 | -0.8 | [-2.1, +0.6] |

# Leaf crops (photo level: every photo counts once)

| Model | A | B | acc A | acc B | A - B | 95% CI |
|---|---|---|---|---|---|---|
| baseline_color | crop_frac_correct | whole_correct | 24.9 | 18.6 | +6.4 | [+5.4, +7.4] * |
| segmented | crop_frac_correct | whole_correct | 27.8 | 19.6 | +8.2 | [+7.1, +9.3] * |
| strong_aug | crop_frac_correct | whole_correct | 30.3 | 19.7 | +10.6 | [+9.4, +11.8] * |
| baseline_color | avg_correct | whole_correct | 25.4 | 18.6 | +6.8 | [+5.7, +7.9] * |
| segmented | avg_correct | whole_correct | 29.2 | 19.6 | +9.6 | [+8.3, +10.9] * |
| strong_aug | avg_correct | whole_correct | 32.3 | 19.7 | +12.6 | [+11.2, +14.1] * |
| strong_aug vs baseline_color | crop_frac_correct | crop_frac_correct | 30.3 | 24.9 | +5.3 | [+4.0, +6.7] * |
| strong_aug vs baseline_color | whole_correct | whole_correct | 19.7 | 18.6 | +1.1 | [-0.2, +2.3] |

# Field accuracy per class (mean over 3 seeds, %)

| Class | n | PV baseline | ImageNet + 20/class | PV + 20/class |
|---|---|---|---|---|
| Pepper (bell): healthy | 41 | 72.4 | 62.6 | 59.3 |
| Tomato: Late blight | 91 | 66.7 | 41.0 | 50.9 |
| Corn: Cercospora leaf spot Gray leaf spot | 47 | 66.0 | 48.9 | 47.5 |
| Grape: Black rot | 44 | 50.0 | 66.7 | 74.2 |
| Squash: Powdery mildew | 110 | 47.6 | 90.3 | 87.6 |
| Pepper (bell): Bacterial spot | 51 | 22.9 | 33.3 | 35.9 |
| Blueberry: healthy | 96 | 22.2 | 45.5 | 40.3 |
| Grape: healthy | 49 | 20.4 | 66.0 | 67.3 |
| Tomato: Early blight | 68 | 19.6 | 27.9 | 27.9 |
| Corn: Common rust | 96 | 18.8 | 62.8 | 59.7 |
| Potato: Early blight | 96 | 17.4 | 21.5 | 19.1 |
| Apple: Apple scab | 73 | 17.4 | 42.0 | 42.0 |
| Tomato: Septoria leaf spot | 130 | 16.4 | 37.7 | 30.3 |
| Corn: Northern Leaf Blight | 170 | 15.1 | 69.2 | 69.4 |
| Apple: healthy | 71 | 8.5 | 66.7 | 70.0 |
| Apple: Cedar apple rust | 69 | 8.2 | 56.0 | 52.2 |
| Tomato: Tomato Yellow Leaf Curl Virus | 55 | 7.3 | 70.9 | 63.6 |
| Strawberry: healthy | 76 | 4.8 | 70.2 | 61.4 |
| Raspberry: healthy | 99 | 4.0 | 70.4 | 65.3 |
| Potato: Late blight | 81 | 2.5 | 37.9 | 38.7 |
| Soybean: healthy | 45 | 2.2 | 70.4 | 68.1 |
| Peach: healthy | 92 | 1.1 | 70.3 | 56.2 |
| Tomato: Leaf Mold | 71 | 0.9 | 28.6 | 35.7 |
| Tomato: healthy | 43 | 0.8 | 34.1 | 41.9 |
| Tomato: Bacterial spot | 89 | 0.4 | 16.9 | 16.5 |
| Cherry: healthy | 37 | 0.0 | 78.4 | 57.7 |
| Tomato: Tomato mosaic virus | 34 | 0.0 | 33.3 | 39.2 |

# Joint (crop + disease) vs species-only accuracy (mean over 3 seeds, %)

| Model | joint | species only |
|---|---|---|
| PV baseline | 18.5 | 39.1 |
| ImageNet + 20/class | 52.9 | 72.9 |
| PV + 20/class | 51.0 | 70.5 |
