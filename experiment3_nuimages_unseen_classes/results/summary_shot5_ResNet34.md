Dataset: nuimages. Truth: shot5. Architectures: ResNet34. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch     |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:---------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | ResNet34 |         72 |         24 |      79.14 |      93.33 |            49.63 |             62.36 |                  3.43 |               1.39 |
| S3      | ResNet34 |         72 |         24 |      62.53 |      87.9  |            49.64 |             60.46 |                  2.7  |               1.27 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch     | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:---------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| ResNet34 | R1       |       20 | 0.01 | 0      |       87.04 |    60.02 |         81.15 |  5    |       6.61 |   178.37 |          390.58 |  1.31 |
| ResNet34 | R1       |       60 | 0.1  | 0      |       86.65 |    59.83 |         81.1  | 17.3  |      14.74 |   244.43 |          392.88 |  1.05 |
| ResNet34 | R1       |       20 | 0.01 | 0.0005 |       87.21 |    58.99 |         80.96 |  7.21 |       6.11 |   169.65 |          390.03 |  1.01 |
| ResNet34 | R2       |       20 | 0.01 | 0      |       86.39 |    58.11 |         80.14 |  2.48 |       7.76 |   144.25 |          379.04 |  1.92 |
| ResNet34 | R1       |        5 | 0.01 | 0      |       82.27 |    57.81 |         78.4  |  4.31 |       5.66 |   142.6  |          384.51 |  2.44 |
| ResNet34 | R2       |       60 | 0.01 | 0      |       89.19 |    57.62 |         80.9  |  3.36 |       9.18 |   162.74 |          387.79 |  0.92 |
| ResNet34 | R1       |        5 | 0.01 | 0.0005 |       82.56 |    57.61 |         78.48 |  5.46 |       5.32 |   141.83 |          385.03 |  1.8  |
| ResNet34 | R2       |       20 | 0.01 | 0.0005 |       86.76 |    57.51 |         79.54 |  3.72 |       7.51 |   154.08 |          384.45 |  1.16 |
| ResNet34 | R2       |        5 | 0.01 | 0      |       79.83 |    56.93 |         77.68 |  5.8  |       6.99 |   150.18 |          386.98 |  2.24 |
| ResNet34 | R1       |       20 | 0.1  | 0      |       84.86 |    56.64 |         79.55 |  4.65 |       6.74 |   131.84 |          343.83 |  4.66 |
| ResNet34 | R2       |        5 | 0.01 | 0.0005 |       79.99 |    56.57 |         77.51 |  3.39 |       5.7  |   144.7  |          377.2  | 16.34 |
| ResNet34 | R2       |       60 | 0.01 | 0.0005 |       89.78 |    56.54 |         81.03 |  8.2  |       8.64 |   160.75 |          389.37 |  0.53 |
| ResNet34 | R1       |       60 | 0.01 | 0      |       87.74 |    56.48 |         80.67 | 11.08 |       9.65 |   208.02 |          398.3  |  1.02 |
| ResNet34 | R2       |       60 | 0.1  | 0      |       87.46 |    56.07 |         79.8  |  5.78 |       8.85 |   162.34 |          337.33 |  1.99 |
| ResNet34 | R1       |       20 | 0.1  | 0.0005 |       87.49 |    55.9  |         78.38 |  9.36 |       5.63 |    99.08 |          362.04 |  0.67 |
| ResNet34 | R2       |       60 | 0.1  | 0.0005 |       90.55 |    55.27 |         78.16 | 11.25 |       7.07 |    93.35 |          327.34 |  0.35 |
| ResNet34 | R1       |        5 | 0.1  | 0.0005 |       77.04 |    55.06 |         74.49 |  5.07 |       4.91 |    83.64 |          323.49 |  5.46 |
| ResNet34 | R1       |       60 | 0.01 | 0.0005 |       88.23 |    54.89 |         79.71 | 12.07 |       9.35 |   172.91 |          395.91 |  0.73 |
| ResNet34 | R2       |       20 | 0.1  | 0      |       82.59 |    54.13 |         77.05 |  2.67 |       5.85 |    85.9  |          279.54 | 14.13 |
| ResNet34 | R2       |       20 | 0.1  | 0.0005 |       86.79 |    53.68 |         77.31 | 11.19 |       6.16 |   118.77 |          348.61 |  1.11 |
| ResNet34 | R2       |        5 | 0.1  | 0.0005 |       73.58 |    53.3  |         74.5  |  2.46 |       4.23 |    62.21 |          275.35 | 39.47 |
| ResNet34 | R1       |        5 | 0.1  | 0      |       75.95 |    52.69 |         73.73 |  4.72 |       5.04 |    65.14 |          280.13 | 30.81 |
| ResNet34 | R1       |       60 | 0.1  | 0.0005 |       89.42 |    52.56 |         77.58 | 10.33 |       7.76 |    83    |          339.85 |  0.53 |
| ResNet34 | R2       |        5 | 0.1  | 0      |       73.13 |    50.94 |         72.48 |  2.38 |       4.25 |    49.24 |          240.23 | 39.58 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (1103 of 2484 pairs) | S3 (new type) (1012 of 2484 pairs) | S2+S3 (test) (2115 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 92.4% (79-99) | 24.3% (8-46) | 59.8% (45-75) |
| Baseline: seen-class balanced accuracy | 91.3% (77-98) | 30.8% (9-58) | 62.4% (46-78) |
| Participation ratio | 64.5% (46-80) | 32.3% (13-55) | 49.1% (35-63) |
| Per-class participation ratio | 79.7% (62-92) | 46.0% (26-68) | 63.6% (50-76) |
| RankMe | 91.0% (81-97) | 72.5% (54-89) | 82.2% (72-90) |
| Numerical rank | 86.9% (72-95) | 63.4% (46-77) | 75.7% (64-84) |
| Per-class numerical rank | 92.7% (81-99) | 67.8% (47-87) | 80.8% (69-91) |
| NC1 | 21.9% (9-42) | 74.0% (52-91) | 46.9% (33-62) |
| Ceiling (truth from the other seeds) | 98.9% | 96.4% | 97.7% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (193 of 276 pairs) | S3 (new type) (179 of 276 pairs) | S2+S3 (test) (372 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 86.5% | 25.7% | 57.3% |
| Baseline: seen-class balanced accuracy | 86.0% | 30.7% | 59.4% |
| Participation ratio | 60.1% | 36.9% | 48.9% |
| Per-class participation ratio | 76.7% | 44.7% | 61.3% |
| RankMe | 88.1% | 63.1% | 76.1% |
| Numerical rank | 79.3% | 60.9% | 70.4% |
| Per-class numerical rank | 86.0% | 62.6% | 74.7% |
| NC1 | 20.7% | 69.8% | 44.4% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (36 pairs) | only epochs (191 pairs) | only learning rate (99 pairs) | only weight decay (44 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 75.0% | 59.7% | 78.8% | 31.8% |
| Baseline: seen-class balanced accuracy | 88.9% | 59.7% | 87.9% | 34.1% |
| Participation ratio | 72.2% | 46.6% | 50.5% | 40.9% |
| Per-class participation ratio | 61.1% | 59.7% | 85.9% | 65.9% |
| RankMe | 72.2% | 64.9% | 93.9% | 95.5% |
| Numerical rank | 77.8% | 67.3% | 85.4% | 72.7% |
| Per-class numerical rank | 72.2% | 60.7% | 98.0% | 88.6% |
| NC1 | 33.3% | 48.7% | 38.4% | 81.8% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 ResNet34 | S3 ResNet34 |
|---|---|---|
| Baseline: seen-class test accuracy | 2.17 | 10.11 |
| Baseline: seen-class balanced accuracy | 2.17 | 10.82 |
| Participation ratio | 3.16 | 0.00 |
| Per-class participation ratio | 3.16 | 0.00 |
| RankMe | 3.16 | 0.00 |
| Numerical rank | 0.00 | 2.79 |
| Per-class numerical rank | 2.89 | 0.00 |
| NC1 | 10.32 | 5.30 |
| Random pick (expected) | 5.16 | 5.57 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 ResNet34 | S3 ResNet34 |
|---|---|---|
| Baseline: seen-class test accuracy | +0.75 | -0.45 |
| Baseline: seen-class balanced accuracy | +0.75 | -0.35 |
| Participation ratio | +0.22 | -0.24 |
| Per-class participation ratio | +0.54 | -0.08 |
| RankMe | +0.77 | +0.35 |
| Numerical rank | +0.69 | +0.32 |
| Per-class numerical rank | +0.77 | +0.33 |
| NC1 | -0.58 | +0.36 |
