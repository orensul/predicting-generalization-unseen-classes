Dataset: nuscenes. Truth: shot5. Architectures: MobileNetV2. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch        |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:------------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | MobileNetV2 |         72 |         24 |      73.68 |      85.64 |            46.82 |             57.51 |                  3.13 |               1.31 |
| S3      | MobileNetV2 |         72 |         24 |      49.15 |      74.44 |            46.77 |             56.32 |                  3.15 |               1.38 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch        | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:------------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| MobileNetV2 | R2       |       60 | 0.01 | 0      |       75.56 |    56.11 |         76.04 |  6.66 |       9.85 |   467.35 |          336.44 |  1.81 |
| MobileNetV2 | R1       |       20 | 0.01 | 0      |       73.48 |    55.68 |         72.65 | 12.9  |      11.2  |   547.15 |          336.48 |  2.48 |
| MobileNetV2 | R1       |       60 | 0.01 | 0      |       74.93 |    55.66 |         73.59 | 21.85 |      16.88 |   627.54 |          336.45 |  2.2  |
| MobileNetV2 | R2       |       60 | 0.01 | 0.0005 |       76.96 |    55.42 |         77.03 | 12.21 |       9.73 |   473.7  |          336.46 |  1.71 |
| MobileNetV2 | R1       |       20 | 0.01 | 0.0005 |       74.24 |    54.77 |         73.66 | 13.43 |      10.87 |   534.24 |          336.44 |  2.43 |
| MobileNetV2 | R2       |       20 | 0.01 | 0.0005 |       72.19 |    54.54 |         73.9  |  9.91 |       9.28 |   483.77 |          336.49 |  2.57 |
| MobileNetV2 | R2       |       20 | 0.01 | 0      |       71.34 |    54.48 |         73.61 |  8.3  |       9.1  |   478.36 |          336.49 |  2.28 |
| MobileNetV2 | R1       |       60 | 0.01 | 0.0005 |       76.48 |    53.85 |         74.66 | 17.52 |      13.54 |   567.01 |          336.44 |  2.04 |
| MobileNetV2 | R1       |        5 | 0.01 | 0.0005 |       68.35 |    53.24 |         70.14 |  8.48 |       8.22 |   480.96 |          336.44 |  3.69 |
| MobileNetV2 | R2       |        5 | 0.01 | 0.0005 |       64.85 |    53.18 |         69.45 | 10.24 |      10.53 |   526.82 |          336.49 |  4.28 |
| MobileNetV2 | R2       |       60 | 0.1  | 0      |       77.07 |    53.1  |         75.4  |  8.17 |       7.33 |   373.27 |          331.57 |  2.55 |
| MobileNetV2 | R2       |        5 | 0.01 | 0      |       64.82 |    52.97 |         69.4  | 10.84 |      10.9  |   533.16 |          336.49 |  4.5  |
| MobileNetV2 | R1       |       60 | 0.1  | 0      |       76.14 |    52.88 |         74.6  | 14.08 |       9.66 |   439.51 |          335.91 |  2.97 |
| MobileNetV2 | R1       |        5 | 0.01 | 0      |       68.09 |    52.06 |         70.34 |  8.01 |       8.13 |   479.9  |          336.46 |  3.73 |
| MobileNetV2 | R1       |       20 | 0.1  | 0      |       73    |    51.69 |         71.93 |  9.71 |       6.48 |   306.07 |          334.3  |  4.06 |
| MobileNetV2 | R1       |       60 | 0.1  | 0.0005 |       79.68 |    51.67 |         72.1  |  9.57 |       5.37 |   119.98 |          317.39 |  2.94 |
| MobileNetV2 | R2       |       60 | 0.1  | 0.0005 |       79.85 |    51.13 |         72.67 |  9.42 |       5.09 |   119.09 |          293.45 |  1.93 |
| MobileNetV2 | R1       |       20 | 0.1  | 0.0005 |       77.79 |    50.6  |         72.16 |  8.72 |       4.94 |   136.95 |          317.4  |  2.77 |
| MobileNetV2 | R2       |        5 | 0.1  | 0      |       63.76 |    49.9  |         69.01 |  2.62 |       3.98 |   225.64 |          315.26 | 12.25 |
| MobileNetV2 | R2       |        5 | 0.1  | 0.0005 |       65.39 |    48.55 |         69.47 |  5.24 |       4.42 |   173.67 |          315.38 |  9.29 |
| MobileNetV2 | R2       |       20 | 0.1  | 0      |       72.03 |    48.51 |         70.93 |  5.54 |       5.91 |   283.7  |          324.81 |  3.23 |
| MobileNetV2 | R1       |        5 | 0.1  | 0      |       67.65 |    48.33 |         68.73 |  5.28 |       4.61 |   178.32 |          321.11 |  7.04 |
| MobileNetV2 | R1       |        5 | 0.1  | 0.0005 |       68.01 |    48.05 |         68.56 |  6.58 |       4.38 |   145.9  |          317.5  |  5.27 |
| MobileNetV2 | R2       |       20 | 0.1  | 0.0005 |       76.63 |    47.84 |         70.75 |  8.94 |       5.1  |   145.39 |          312.54 |  1.98 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (1110 of 2484 pairs) | S3 (new type) (1096 of 2484 pairs) | S2+S3 (test) (2206 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 84.1% (68-95) | 35.1% (14-59) | 59.8% (46-74) |
| Baseline: seen-class balanced accuracy | 89.7% (80-97) | 37.9% (17-60) | 64.0% (52-77) |
| Participation ratio | 85.9% (75-95) | 55.1% (35-73) | 70.6% (58-81) |
| Per-class participation ratio | 88.0% (73-96) | 91.0% (81-98) | 89.5% (82-96) |
| RankMe | 72.3% (52-89) | 95.8% (91-99) | 84.0% (73-93) |
| Numerical rank | 73.1% (54-88) | 90.3% (83-96) | 81.7% (71-90) |
| Per-class numerical rank | 73.8% (54-88) | 95.9% (92-98) | 84.8% (76-92) |
| NC1 | 10.6% (2-26) | 55.1% (30-76) | 32.7% (18-48) |
| Ceiling (truth from the other seeds) | 98.5% | 98.5% | 98.5% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (183 of 276 pairs) | S3 (new type) (179 of 276 pairs) | S2+S3 (test) (362 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 83.1% | 40.8% | 62.2% |
| Baseline: seen-class balanced accuracy | 86.9% | 43.0% | 65.2% |
| Participation ratio | 85.2% | 57.0% | 71.3% |
| Per-class participation ratio | 81.4% | 89.9% | 85.6% |
| RankMe | 69.4% | 94.4% | 81.8% |
| Numerical rank | 70.5% | 85.8% | 78.0% |
| Per-class numerical rank | 66.7% | 94.4% | 80.4% |
| NC1 | 11.5% | 48.6% | 29.8% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (21 pairs) | only epochs (149 pairs) | only learning rate (131 pairs) | only weight decay (23 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 64.3% | 89.3% | 27.1% | 21.7% |
| Baseline: seen-class balanced accuracy | 57.1% | 89.3% | 32.1% | 21.7% |
| Participation ratio | 52.4% | 74.5% | 84.0% | 43.5% |
| Per-class participation ratio | 42.9% | 80.5% | 99.2% | 73.9% |
| RankMe | 47.6% | 53.7% | 99.2% | 73.9% |
| Numerical rank | 52.4% | 51.0% | 90.1% | 67.4% |
| Per-class numerical rank | 64.3% | 50.3% | 99.2% | 76.1% |
| NC1 | 52.4% | 22.1% | 30.5% | 78.3% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 MobileNetV2 | S3 MobileNetV2 |
|---|---|---|
| Baseline: seen-class test accuracy | 2.30 | 9.26 |
| Baseline: seen-class balanced accuracy | 0.98 | 9.49 |
| Participation ratio | 1.70 | 0.80 |
| Per-class participation ratio | 1.70 | 0.80 |
| RankMe | 1.70 | 0.80 |
| Numerical rank | 2.47 | 0.00 |
| Per-class numerical rank | 3.29 | 0.00 |
| NC1 | 8.95 | 5.07 |
| Random pick (expected) | 4.53 | 4.77 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 MobileNetV2 | S3 MobileNetV2 |
|---|---|---|
| Baseline: seen-class test accuracy | +0.67 | -0.24 |
| Baseline: seen-class balanced accuracy | +0.77 | -0.18 |
| Participation ratio | +0.70 | +0.07 |
| Per-class participation ratio | +0.64 | +0.74 |
| RankMe | +0.36 | +0.81 |
| Numerical rank | +0.39 | +0.83 |
| Per-class numerical rank | +0.31 | +0.87 |
| NC1 | -0.71 | +0.01 |
