Dataset: nuscenes. Truth: shot5. Architectures: MobileNetV3L. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch         |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:-------------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | MobileNetV3L |         72 |         24 |      75.79 |      85.27 |            45.72 |             53.93 |                  2.3  |               1.31 |
| S3      | MobileNetV3L |         72 |         24 |      56.34 |      74.51 |            39.54 |             50.46 |                  3.52 |               1.73 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch         | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |   PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:-------------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|-----:|-----------:|---------:|----------------:|------:|
| MobileNetV3L | R2       |       60 | 0.01 | 0      |       76.08 |    51.98 |         76.29 | 8.39 |       7.11 |   275.97 |          334.56 |  3.05 |
| MobileNetV3L | R1       |       20 | 0.01 | 0      |       74.54 |    51.09 |         73.35 | 6.4  |       5.55 |   198.53 |          327.34 |  2.98 |
| MobileNetV3L | R2       |       60 | 0.1  | 0      |       78.98 |    50.51 |         74.64 | 8.84 |       5.5  |   101.24 |          237.68 |  4.04 |
| MobileNetV3L | R2       |       20 | 0.01 | 0      |       72.37 |    50.21 |         74.2  | 7.16 |       6.36 |   261.99 |          334.64 |  2.72 |
| MobileNetV3L | R2       |       60 | 0.01 | 0.0005 |       77.38 |    50.19 |         75.77 | 7.31 |       5.68 |    88.65 |          263.06 |  3.49 |
| MobileNetV3L | R2       |       20 | 0.1  | 0      |       75.73 |    49.17 |         74.09 | 8.31 |       5.39 |    89.11 |          235.73 |  3.67 |
| MobileNetV3L | R2       |        5 | 0.01 | 0      |       66.45 |    49.11 |         71.83 | 5.47 |       5.18 |   234.82 |          331.9  |  3.78 |
| MobileNetV3L | R1       |       20 | 0.01 | 0.0005 |       74.81 |    48.97 |         73.16 | 5.94 |       5.19 |   119.54 |          294.91 |  2.91 |
| MobileNetV3L | R2       |        5 | 0.01 | 0.0005 |       66.85 |    48.93 |         71.62 | 5.34 |       5.11 |   201.49 |          327.12 |  3.58 |
| MobileNetV3L | R2       |       20 | 0.01 | 0.0005 |       73.01 |    48.63 |         73.93 | 6.39 |       5.48 |   170.46 |          321.38 |  2.71 |
| MobileNetV3L | R1       |       60 | 0.01 | 0      |       75.03 |    48.6  |         73.55 | 8.49 |       7.24 |   223.24 |          331.99 |  4.12 |
| MobileNetV3L | R1       |        5 | 0.01 | 0      |       69.6  |    47.83 |         71.69 | 4.54 |       4.05 |   140.78 |          300.67 |  2.73 |
| MobileNetV3L | R1       |       20 | 0.1  | 0      |       76.83 |    47.22 |         71.78 | 8.25 |       5.12 |    71.47 |          204.23 |  4.82 |
| MobileNetV3L | R1       |        5 | 0.01 | 0.0005 |       69.54 |    46.7  |         70.17 | 4.32 |       3.91 |   114.57 |          282.93 |  2.75 |
| MobileNetV3L | R2       |        5 | 0.1  | 0      |       69.97 |    45.77 |         72.29 | 7.13 |       4.4  |    88.75 |          224.08 |  6.91 |
| MobileNetV3L | R1       |        5 | 0.1  | 0      |       72.28 |    45.53 |         70.52 | 5.72 |       3.89 |    50.4  |          167.6  |  3.84 |
| MobileNetV3L | R1       |       60 | 0.1  | 0      |       77.04 |    45.46 |         70.02 | 9.41 |       6.59 |    94.81 |          244.21 |  3.98 |
| MobileNetV3L | R1       |        5 | 0.1  | 0.0005 |       71.49 |    45.03 |         66.46 | 4.47 |       3.63 |    19.87 |           70.85 |  1.52 |
| MobileNetV3L | R1       |       60 | 0.01 | 0.0005 |       76.85 |    45.01 |         71.55 | 7.4  |       5.89 |    65.46 |          220.65 |  4.31 |
| MobileNetV3L | R2       |       60 | 0.1  | 0.0005 |       79.42 |    44.9  |         63.16 | 6.49 |       4.65 |    16.8  |           52.36 |  1.04 |
| MobileNetV3L | R2       |        5 | 0.1  | 0.0005 |       70.73 |    44.72 |         70.32 | 5.95 |       4.17 |    27.77 |          114.03 |  1.8  |
| MobileNetV3L | R2       |       20 | 0.1  | 0.0005 |       77.34 |    44.11 |         63.26 | 6.3  |       4.72 |    18.27 |           51.72 |  1.28 |
| MobileNetV3L | R1       |       60 | 0.1  | 0.0005 |       79.52 |    43.7  |         62.64 | 5.78 |       4.37 |    19.16 |           43.93 |  1.3  |
| MobileNetV3L | R1       |       20 | 0.1  | 0.0005 |       78.34 |    43.63 |         63.37 | 5.48 |       4.31 |    18.77 |           42.98 |  1.46 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (806 of 2484 pairs) | S3 (new type) (988 of 2484 pairs) | S2+S3 (test) (1794 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 74.4% (51-90) | 20.4% (6-40) | 44.7% (29-60) |
| Baseline: seen-class balanced accuracy | 83.9% (66-95) | 24.1% (10-43) | 50.9% (36-66) |
| Participation ratio | 85.6% (69-95) | 50.2% (31-70) | 66.1% (52-79) |
| Per-class participation ratio | 89.6% (77-97) | 70.3% (50-88) | 79.0% (68-90) |
| RankMe | 76.1% (56-91) | 97.2% (93-100) | 87.7% (79-95) |
| Numerical rank | 76.9% (56-92) | 97.2% (93-100) | 88.0% (79-95) |
| Per-class numerical rank | 77.2% (56-92) | 97.7% (93-100) | 88.5% (79-95) |
| NC1 | 75.4% (56-90) | 73.8% (53-89) | 74.5% (60-86) |
| Ceiling (truth from the other seeds) | 95.8% | 98.5% | 97.3% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (149 of 276 pairs) | S3 (new type) (171 of 276 pairs) | S2+S3 (test) (320 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 71.8% | 24.6% | 46.6% |
| Baseline: seen-class balanced accuracy | 79.2% | 28.7% | 52.2% |
| Participation ratio | 83.2% | 49.7% | 65.3% |
| Per-class participation ratio | 88.6% | 64.3% | 75.6% |
| RankMe | 75.2% | 97.1% | 86.9% |
| Numerical rank | 77.9% | 94.7% | 86.9% |
| Per-class numerical rank | 76.5% | 96.5% | 87.2% |
| NC1 | 75.8% | 66.1% | 70.6% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (38 pairs) | only epochs (97 pairs) | only learning rate (67 pairs) | only weight decay (44 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 76.3% | 67.0% | 0.0% | 18.2% |
| Baseline: seen-class balanced accuracy | 18.4% | 67.0% | 10.4% | 59.1% |
| Participation ratio | 55.3% | 61.9% | 49.3% | 100.0% |
| Per-class participation ratio | 44.7% | 61.9% | 100.0% | 100.0% |
| RankMe | 78.9% | 63.9% | 100.0% | 100.0% |
| Numerical rank | 73.7% | 67.0% | 100.0% | 100.0% |
| Per-class numerical rank | 86.8% | 75.3% | 100.0% | 100.0% |
| NC1 | 42.1% | 50.5% | 71.6% | 88.6% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 MobileNetV3L | S3 MobileNetV3L |
|---|---|---|
| Baseline: seen-class test accuracy | 0.00 | 10.23 |
| Baseline: seen-class balanced accuracy | 5.28 | 10.47 |
| Participation ratio | 0.44 | 8.19 |
| Per-class participation ratio | 0.44 | 3.83 |
| RankMe | 0.44 | 0.00 |
| Numerical rank | 0.44 | 3.83 |
| Per-class numerical rank | 3.32 | 0.66 |
| NC1 | 6.70 | 6.14 |
| Random pick (expected) | 4.66 | 4.97 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 MobileNetV3L | S3 MobileNetV3L |
|---|---|---|
| Baseline: seen-class test accuracy | +0.39 | -0.51 |
| Baseline: seen-class balanced accuracy | +0.53 | -0.45 |
| Participation ratio | +0.68 | +0.01 |
| Per-class participation ratio | +0.78 | +0.37 |
| RankMe | +0.51 | +0.89 |
| Numerical rank | +0.55 | +0.85 |
| Per-class numerical rank | +0.54 | +0.88 |
| NC1 | +0.41 | +0.34 |
