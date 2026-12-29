Dataset: nuimages. Truth: shot5. Architectures: MobileNetV2. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch        |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:------------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | MobileNetV2 |         72 |         24 |      78.66 |      92.14 |            50.02 |             60.62 |                  2.94 |               1.3  |
| S3      | MobileNetV2 |         72 |         24 |      59.25 |      85.59 |            48.31 |             57.5  |                  3.02 |               1.78 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch        | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:------------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| MobileNetV2 | R1       |       60 | 0.01 | 0      |       85.23 |    59.03 |         79.28 | 16.83 |      15.18 |   612.79 |          406.91 |  1.03 |
| MobileNetV2 | R2       |       60 | 0.01 | 0.0005 |       86.78 |    57.87 |         79.45 | 14.65 |       9.59 |   446.96 |          406.91 |  0.58 |
| MobileNetV2 | R2       |       60 | 0.01 | 0      |       85.03 |    57.67 |         78.14 |  9.03 |       9.99 |   460.45 |          406.91 |  0.74 |
| MobileNetV2 | R1       |       20 | 0.01 | 0.0005 |       83.67 |    57.34 |         77.63 | 12.78 |       8.45 |   497.04 |          406.91 |  1.17 |
| MobileNetV2 | R2       |       20 | 0.01 | 0.0005 |       81.07 |    56.86 |         76.71 | 12.52 |       9.52 |   490.41 |          406.91 |  1.24 |
| MobileNetV2 | R2       |       20 | 0.01 | 0      |       79.98 |    56.72 |         76.3  |  9.41 |       9.83 |   485.96 |          406.91 |  1.18 |
| MobileNetV2 | R1       |       20 | 0.01 | 0      |       82.98 |    56.71 |         76.83 |  9.22 |       8.58 |   504.49 |          406.91 |  1.26 |
| MobileNetV2 | R1       |       60 | 0.01 | 0.0005 |       86.53 |    56.52 |         79.17 | 15.92 |      13.74 |   541.97 |          406.91 |  0.85 |
| MobileNetV2 | R2       |       60 | 0.1  | 0      |       86.72 |    55.46 |         78.32 |  7.92 |       7.84 |   344.86 |          398.82 |  0.84 |
| MobileNetV2 | R1       |       60 | 0.1  | 0.0005 |       88.66 |    54.22 |         76.49 |  9.01 |       5.09 |   103.49 |          378.59 |  0.7  |
| MobileNetV2 | R1       |       60 | 0.1  | 0      |       86.19 |    54.21 |         78.03 |  9.85 |       7.91 |   368.47 |          405.23 |  1.19 |
| MobileNetV2 | R2       |       60 | 0.1  | 0.0005 |       88.54 |    54.2  |         76.45 |  9.62 |       6.03 |   117.71 |          361.68 |  1    |
| MobileNetV2 | R2       |        5 | 0.01 | 0      |       72.17 |    53.74 |         71.89 | 12.7  |      11.02 |   527.52 |          406.91 |  2.4  |
| MobileNetV2 | R2       |       20 | 0.1  | 0      |       80.9  |    53.64 |         75.19 |  6.65 |       6.71 |   313.46 |          397.45 |  1.69 |
| MobileNetV2 | R2       |        5 | 0.01 | 0.0005 |       72.62 |    53.6  |         72.13 | 13.27 |      11.25 |   529.48 |          406.91 |  2.32 |
| MobileNetV2 | R1       |       20 | 0.1  | 0.0005 |       86.65 |    53.53 |         76.19 |  8.97 |       4.49 |   120.44 |          379.43 |  0.94 |
| MobileNetV2 | R1       |        5 | 0.01 | 0.0005 |       76.86 |    53.36 |         72.72 |  9.78 |       7.96 |   468.31 |          406.89 |  2.08 |
| MobileNetV2 | R1       |        5 | 0.01 | 0      |       76.86 |    53.24 |         72.46 |  9.48 |       8.14 |   476.98 |          406.91 |  2.19 |
| MobileNetV2 | R2       |       20 | 0.1  | 0.0005 |       86.18 |    53.1  |         73.91 |  9.67 |       5.37 |   140.04 |          380.2  |  0.83 |
| MobileNetV2 | R1       |       20 | 0.1  | 0      |       82.99 |    52.32 |         75.12 |  7.74 |       5.34 |   248.19 |          397.42 |  1.78 |
| MobileNetV2 | R1       |        5 | 0.1  | 0      |       73.81 |    50.43 |         70.68 |  4.47 |       5    |   181.26 |          388.37 |  5.08 |
| MobileNetV2 | R2       |        5 | 0.1  | 0.0005 |       75.12 |    50.35 |         71.72 |  5.85 |       5.17 |   175.97 |          386.88 |  7.23 |
| MobileNetV2 | R1       |        5 | 0.1  | 0.0005 |       78.11 |    49.85 |         71.27 |  7.18 |       4.37 |   131.29 |          378.08 |  2.67 |
| MobileNetV2 | R2       |        5 | 0.1  | 0      |       71.37 |    49.35 |         70.25 |  2.67 |       4.42 |   234.74 |          388.29 | 11.38 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (1061 of 2484 pairs) | S3 (new type) (748 of 2484 pairs) | S2+S3 (test) (1809 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 91.6% (80-98) | 61.5% (35-82) | 79.2% (67-89) |
| Baseline: seen-class balanced accuracy | 96.2% (92-99) | 64.3% (39-84) | 83.0% (72-92) |
| Participation ratio | 79.0% (57-92) | 78.2% (61-90) | 78.7% (65-88) |
| Per-class participation ratio | 79.7% (58-94) | 94.1% (88-98) | 85.7% (74-95) |
| RankMe | 68.6% (42-88) | 91.2% (82-97) | 77.9% (62-90) |
| Numerical rank | 72.1% (50-88) | 79.4% (68-90) | 75.2% (61-85) |
| Per-class numerical rank | 71.7% (50-87) | 87.2% (78-94) | 78.1% (65-88) |
| NC1 | 11.5% (2-29) | 19.7% (5-43) | 14.9% (6-27) |
| Ceiling (truth from the other seeds) | 98.3% | 97.2% | 97.8% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (190 of 276 pairs) | S3 (new type) (161 of 276 pairs) | S2+S3 (test) (351 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 87.6% | 54.0% | 72.2% |
| Baseline: seen-class balanced accuracy | 92.1% | 59.0% | 76.9% |
| Participation ratio | 73.7% | 74.5% | 74.1% |
| Per-class participation ratio | 74.7% | 88.2% | 80.9% |
| RankMe | 64.7% | 84.5% | 73.8% |
| Numerical rank | 69.5% | 78.6% | 73.6% |
| Per-class numerical rank | 69.2% | 82.9% | 75.5% |
| NC1 | 13.7% | 29.2% | 20.8% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (14 pairs) | only epochs (153 pairs) | only learning rate (74 pairs) | only weight decay (15 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 57.1% | 98.0% | 27.0% | 60.0% |
| Baseline: seen-class balanced accuracy | 50.0% | 98.0% | 40.5% | 60.0% |
| Participation ratio | 42.9% | 80.4% | 79.7% | 86.7% |
| Per-class participation ratio | 42.9% | 75.2% | 98.6% | 40.0% |
| RankMe | 64.3% | 52.9% | 98.6% | 40.0% |
| Numerical rank | 50.0% | 55.6% | 83.8% | 40.0% |
| Per-class numerical rank | 57.1% | 59.8% | 93.9% | 33.3% |
| NC1 | 42.9% | 3.3% | 24.3% | 26.7% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 MobileNetV2 | S3 MobileNetV2 |
|---|---|---|
| Baseline: seen-class test accuracy | 3.08 | 8.41 |
| Baseline: seen-class balanced accuracy | 1.28 | 3.09 |
| Participation ratio | 0.00 | 3.09 |
| Per-class participation ratio | 0.00 | 0.07 |
| RankMe | 0.00 | 0.07 |
| Numerical rank | 3.02 | 1.68 |
| Per-class numerical rank | 3.02 | 1.68 |
| NC1 | 10.61 | 8.82 |
| Random pick (expected) | 5.09 | 4.42 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 MobileNetV2 | S3 MobileNetV2 |
|---|---|---|
| Baseline: seen-class test accuracy | +0.79 | +0.13 |
| Baseline: seen-class balanced accuracy | +0.86 | +0.22 |
| Participation ratio | +0.53 | +0.57 |
| Per-class participation ratio | +0.47 | +0.81 |
| RankMe | +0.29 | +0.73 |
| Numerical rank | +0.41 | +0.68 |
| Per-class numerical rank | +0.41 | +0.72 |
| NC1 | -0.77 | -0.45 |
