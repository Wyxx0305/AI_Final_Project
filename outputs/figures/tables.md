# Results

## PlantVillage-trained models (mean ± std over 3 seeds, %)

| Training | Lab test | Field test | Field macro-F1 |
|---|---|---|---|
| Colour (baseline) | 99.6 ± 0.0 | 18.5 ± 1.1 | 14.5 ± 0.7 |
| Segmented (no background) | 99.3 ± 0.1 | 19.4 ± 1.5 | 14.7 ± 1.5 |
| Grayscale | 98.9 ± 0.0 | 7.8 ± 1.6 | 3.3 ± 1.0 |
| Colour + strong aug. | 98.8 ± 0.1 | 19.8 ± 0.2 | 17.1 ± 0.7 |

## Train condition x test condition (accuracy %, mean ± std)

| Trained on | PV colour | PV segmented | PV grayscale | PlantDoc (field) |
|---|---|---|---|---|
| Colour (baseline) | 99.6 ± 0.0 | 76.2 ± 3.3 | 52.4 ± 5.0 | 18.5 ± 1.1 |
| Segmented (no background) | 91.3 ± 1.2 | 99.3 ± 0.1 | 35.0 ± 2.6 | 19.4 ± 1.5 |
| Grayscale | 45.9 ± 2.0 | 23.0 ± 5.3 | 98.9 ± 0.0 | 7.8 ± 1.6 |
| Colour + strong aug. | 98.8 ± 0.1 | 74.5 ± 3.3 | 91.4 ± 0.5 | 19.8 ± 0.2 |

## Few-shot fine-tuning on PlantDoc (field accuracy %, mean ± std)

| Start → fine-tune | k=0 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| PV baseline → last layer | 18.5 ± 1.1 | 28.7 ± 1.2 | 33.1 ± 0.3 | 37.3 ± 0.4 |
| PV baseline → all layers | 18.5 ± 1.1 | 36.2 ± 0.9 | 44.2 ± 1.6 | 51.0 ± 0.5 |
| PV strong aug. → last layer | 19.8 ± 0.2 | 30.1 ± 0.7 | 34.4 ± 1.0 | 38.2 ± 1.0 |
| PV strong aug. → all layers | 19.8 ± 0.2 | 38.4 ± 0.4 | 44.0 ± 1.2 | 51.6 ± 0.5 |
| ImageNet only → all layers | – | 34.7 ± 0.5 | 43.6 ± 0.5 | 52.9 ± 1.1 |
| PV baseline → all layers (lr 1e-4) | 18.5 ± 1.1 | 35.0 ± 0.6 | 41.7 ± 1.4 | 48.2 ± 0.9 |
| PV strong aug. → all layers (lr 1e-4) | 19.8 ± 0.2 | 36.8 ± 0.9 | 41.6 ± 1.0 | 48.9 ± 0.3 |

## Same PlantDoc photos, whole image vs leaf crops (accuracy %, mean ± std)

| Model | Whole photo | One leaf crop | All crops averaged |
|---|---|---|---|
| PV colour (baseline) | 18.6 ± 1.0 | 21.1 ± 0.8 | 25.4 ± 0.9 |
| PV segmented | 19.6 ± 1.4 | 23.0 ± 0.1 | 29.2 ± 0.7 |
| PV colour + strong aug. | 19.7 ± 0.2 | 28.6 ± 1.2 | 32.3 ± 1.3 |
| PV baseline + 20 field img/class | 51.2 ± 0.5 | 42.7 ± 0.5 | 52.5 ± 0.6 |
| ImageNet + 20 field img/class | 53.2 ± 1.1 | 40.0 ± 0.2 | 51.2 ± 1.0 |
