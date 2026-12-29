Dataset: nuimages. Truth: shot5. Architectures: MobileNetV3L. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch         |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:-------------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | MobileNetV3L |         72 |         24 |      80.6  |      92.32 |            50.98 |             58.87 |                  2.03 |               1.47 |
| S3      | MobileNetV3L |         72 |         24 |      65.99 |      85.81 |            42.5  |             54.48 |                  3.28 |               1.47 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch         | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:-------------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| MobileNetV3L | R2       |       60 | 0.01 | 0      |       85.28 |    54.61 |         78.15 |  9.69 |       7.75 |   260.48 |          406.86 |  0.84 |
| MobileNetV3L | R2       |       60 | 0.1  | 0      |       88.37 |    54.23 |         77.91 | 10.84 |       5.94 |    86.6  |          283.53 |  0.73 |
| MobileNetV3L | R2       |       20 | 0.01 | 0      |       81.48 |    53.99 |         76.41 |  8.56 |       6.89 |   251.07 |          406.76 |  1.5  |
| MobileNetV3L | R1       |       20 | 0.1  | 0      |       86.65 |    52.94 |         75.68 |  7.52 |       4.86 |    68.07 |          231.01 |  3.31 |
| MobileNetV3L | R2       |        5 | 0.01 | 0      |       73.87 |    52.38 |         73.55 |  6.88 |       5.86 |   235.02 |          406.07 |  2.03 |
| MobileNetV3L | R1       |       20 | 0.01 | 0      |       83.62 |    52.24 |         76.69 |  7.25 |       5.23 |   183.25 |          401.49 |  1.36 |
| MobileNetV3L | R2       |       20 | 0.01 | 0.0005 |       82.23 |    52.24 |         76.11 |  7.77 |       6.14 |   156.94 |          392.65 |  0.81 |
| MobileNetV3L | R1       |       60 | 0.01 | 0      |       85.42 |    52.1  |         78.41 |  8.86 |       7.38 |   231.69 |          406.49 |  1.3  |
| MobileNetV3L | R1       |       20 | 0.01 | 0.0005 |       84.33 |    51.92 |         76.65 |  6.77 |       5.04 |   102.55 |          349.18 |  1.42 |
| MobileNetV3L | R2       |       60 | 0.01 | 0.0005 |       86.94 |    51.7  |         76.88 |  8.11 |       6.46 |    72.18 |          295.55 |  1.24 |
| MobileNetV3L | R1       |        5 | 0.01 | 0.0005 |       77.95 |    51.53 |         73.6  |  5.29 |       4.23 |   107.9  |          348.96 |  1.3  |
| MobileNetV3L | R2       |       20 | 0.1  | 0      |       84.97 |    51.52 |         76.23 |  9.31 |       5.21 |    81.02 |          271.29 |  2.5  |
| MobileNetV3L | R2       |        5 | 0.01 | 0.0005 |       74.55 |    51.46 |         72.72 |  6.59 |       5.54 |   185.22 |          401.01 |  1.58 |
| MobileNetV3L | R2       |        5 | 0.1  | 0      |       78.93 |    51.27 |         74.26 |  8.14 |       4.75 |    97.67 |          290.84 |  1.43 |
| MobileNetV3L | R1       |        5 | 0.01 | 0      |       78.23 |    51.26 |         73.43 |  5.5  |       4.32 |   139.97 |          376.06 |  1.3  |
| MobileNetV3L | R2       |        5 | 0.1  | 0.0005 |       79.07 |    50.36 |         72.21 |  7.46 |       4.88 |    29.75 |          136.76 |  1.01 |
| MobileNetV3L | R2       |       20 | 0.1  | 0.0005 |       86.59 |    49.44 |         69.43 |  7.81 |       5.36 |    19.88 |           64.67 |  0.61 |
| MobileNetV3L | R1       |        5 | 0.1  | 0      |       80.71 |    49.4  |         72.39 |  6.4  |       4.13 |    46.91 |          194.53 |  1.26 |
| MobileNetV3L | R1       |        5 | 0.1  | 0.0005 |       80.67 |    48.99 |         69.54 |  5.59 |       4.11 |    21.63 |           79.8  |  1.14 |
| MobileNetV3L | R2       |       60 | 0.1  | 0.0005 |       88.76 |    48.76 |         68.98 |  7.69 |       5.32 |    17.94 |           64.05 |  0.46 |
| MobileNetV3L | R1       |       20 | 0.1  | 0.0005 |       87.12 |    48.74 |         69.92 |  6.19 |       4.05 |    19.77 |           50.78 |  0.78 |
| MobileNetV3L | R1       |       60 | 0.1  | 0.0005 |       88.49 |    48.46 |         68.9  |  6.24 |       4.28 |    19.56 |           52.92 |  0.76 |
| MobileNetV3L | R1       |       60 | 0.01 | 0.0005 |       87.17 |    47.47 |         74.06 |  7.61 |       6.31 |    55.3  |          249.77 |  1.55 |
| MobileNetV3L | R1       |       60 | 0.1  | 0      |       87.26 |    46.93 |         74.63 |  8.56 |       6.82 |    95.02 |          294.08 |  1.53 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (521 of 2484 pairs) | S3 (new type) (1031 of 2484 pairs) | S2+S3 (test) (1552 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 78.7% (50-94) | 14.3% (4-30) | 35.9% (19-53) |
| Baseline: seen-class balanced accuracy | 80.8% (50-98) | 16.9% (6-32) | 38.3% (22-54) |
| Participation ratio | 78.7% (52-94) | 55.6% (33-77) | 63.3% (45-81) |
| Per-class participation ratio | 66.4% (40-87) | 63.0% (38-87) | 64.2% (46-83) |
| RankMe | 61.6% (41-85) | 91.3% (81-99) | 81.3% (70-92) |
| Numerical rank | 61.7% (41-86) | 90.4% (80-99) | 80.8% (70-92) |
| Per-class numerical rank | 61.2% (40-86) | 89.5% (78-99) | 80.0% (68-92) |
| NC1 | 17.1% (5-38) | 63.3% (40-86) | 47.8% (31-67) |
| Ceiling (truth from the other seeds) | 91.0% | 98.4% | 95.9% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (119 of 276 pairs) | S3 (new type) (176 of 276 pairs) | S2+S3 (test) (295 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 82.4% | 17.0% | 43.4% |
| Baseline: seen-class balanced accuracy | 84.9% | 20.5% | 46.4% |
| Participation ratio | 78.2% | 55.7% | 64.7% |
| Per-class participation ratio | 71.4% | 66.5% | 68.5% |
| RankMe | 63.9% | 88.1% | 78.3% |
| Numerical rank | 63.9% | 86.6% | 77.5% |
| Per-class numerical rank | 63.9% | 85.5% | 76.8% |
| NC1 | 19.3% | 65.9% | 47.1% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (55 pairs) | only epochs (103 pairs) | only learning rate (50 pairs) | only weight decay (56 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 54.5% | 39.8% | 10.0% | 28.6% |
| Baseline: seen-class balanced accuracy | 20.0% | 39.8% | 14.0% | 48.2% |
| Participation ratio | 83.6% | 42.7% | 44.0% | 92.9% |
| Per-class participation ratio | 45.5% | 39.8% | 84.0% | 87.5% |
| RankMe | 72.7% | 65.0% | 90.0% | 94.6% |
| Numerical rank | 69.1% | 62.1% | 90.0% | 94.6% |
| Per-class numerical rank | 62.7% | 66.0% | 90.0% | 94.6% |
| NC1 | 21.8% | 34.0% | 60.0% | 64.3% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 MobileNetV3L | S3 MobileNetV3L |
|---|---|---|
| Baseline: seen-class test accuracy | 0.00 | 10.43 |
| Baseline: seen-class balanced accuracy | 7.52 | 11.97 |
| Participation ratio | 0.00 | 4.89 |
| Per-class participation ratio | 2.82 | 5.35 |
| RankMe | 2.82 | 1.30 |
| Numerical rank | 3.80 | 5.35 |
| Per-class numerical rank | 2.82 | 5.35 |
| NC1 | 6.60 | 5.55 |
| Random pick (expected) | 5.77 | 5.59 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 MobileNetV3L | S3 MobileNetV3L |
|---|---|---|
| Baseline: seen-class test accuracy | +0.41 | -0.65 |
| Baseline: seen-class balanced accuracy | +0.45 | -0.63 |
| Participation ratio | +0.37 | +0.10 |
| Per-class participation ratio | +0.31 | +0.28 |
| RankMe | +0.22 | +0.78 |
| Numerical rank | +0.28 | +0.77 |
| Per-class numerical rank | +0.28 | +0.75 |
| NC1 | -0.52 | +0.28 |
