Dataset: nuimages. Truth: shot5. Architectures: ResNet50. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch     |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:---------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | ResNet50 |         72 |         24 |       70.1 |      93.35 |            43.15 |             63    |                  5.31 |               1.17 |
| S3      | ResNet50 |         72 |         24 |       51.3 |      87.41 |            46.5  |             59.67 |                  3.71 |               2.14 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch     | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:---------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| ResNet50 | R1       |       20 | 0.01 | 0      |       85.54 |    61.26 |         81.89 |  1.11 |       9.98 |   206.29 |          346.88 | 36.1  |
| ResNet50 | R1       |       20 | 0.01 | 0.0005 |       85.87 |    60.81 |         82.03 |  1.19 |      10.74 |   437.53 |          384.98 | 12.2  |
| ResNet50 | R2       |       60 | 0.01 | 0      |       87.02 |    59.47 |         82.54 |  1.03 |       6.5  |   114.25 |          293.76 | 21.23 |
| ResNet50 | R1       |       60 | 0.01 | 0      |       86.51 |    59.43 |         82.6  |  6.28 |      14.5  |   715.74 |          389.56 | 12.9  |
| ResNet50 | R2       |       60 | 0.01 | 0.0005 |       88.52 |    58.36 |         83.17 |  1.54 |       7.91 |   391.83 |          370.17 |  4.18 |
| ResNet50 | R2       |       20 | 0.01 | 0      |       83.15 |    58.23 |         79.98 |  1.02 |       5.24 |    81.98 |          232.64 | 29.28 |
| ResNet50 | R1       |        5 | 0.01 | 0.0005 |       78.94 |    57.79 |         79.18 |  1.01 |       6.35 |    65.7  |          313.31 | 47.19 |
| ResNet50 | R1       |        5 | 0.01 | 0      |       79.29 |    57.73 |         79.07 |  1.37 |       8.01 |   308.21 |          360.52 | 56.06 |
| ResNet50 | R2       |       20 | 0.01 | 0.0005 |       83.67 |    57.64 |         80.74 |  1.01 |       3.92 |    22.59 |          219.3  | 43.69 |
| ResNet50 | R1       |       20 | 0.1  | 0.0005 |       85.77 |    57.08 |         80.24 |  8.31 |       5.54 |   285.84 |          403.32 |  1.08 |
| ResNet50 | R1       |       60 | 0.1  | 0      |       85.15 |    57.07 |         80.16 |  4.8  |      14.91 |   329.33 |          356.3  | 23.87 |
| ResNet50 | R2       |       60 | 0.1  | 0.0005 |       90.21 |    56.84 |         81.79 | 10.62 |       6.81 |   136.91 |          389.46 |  0.39 |
| ResNet50 | R2       |        5 | 0.01 | 0.0005 |       75.33 |    56.69 |         76.76 |  1    |       5.02 |    24.77 |          248.46 | 44.96 |
| ResNet50 | R1       |       60 | 0.01 | 0.0005 |       87.52 |    56.66 |         82.68 | 11.9  |      14.61 |   810.61 |          403.73 |  1.76 |
| ResNet50 | R2       |        5 | 0.01 | 0      |       74.72 |    55.78 |         76.65 |  1    |       5.63 |    13.98 |          238    | 23.78 |
| ResNet50 | R1       |       60 | 0.1  | 0.0005 |       89.25 |    55.45 |         81.39 |  9.04 |       6.62 |   115.46 |          398.5  |  0.54 |
| ResNet50 | R2       |       20 | 0.1  | 0.0005 |       84.03 |    55.34 |         79.83 |  9.23 |       5.92 |   301.72 |          398    |  1.57 |
| ResNet50 | R2       |       60 | 0.1  | 0      |       84.94 |    53.2  |         77.28 |  1.58 |       4.44 |   111.51 |          256.11 | 36.22 |
| ResNet50 | R1       |       20 | 0.1  | 0      |       80.96 |    51.48 |         75.64 |  1.12 |       6.52 |   105.93 |          334.7  | 38.62 |
| ResNet50 | R2       |       20 | 0.1  | 0      |       77.77 |    50.88 |         73.56 |  1.84 |       4.51 |    42.68 |          241.72 | 77.79 |
| ResNet50 | R2       |        5 | 0.1  | 0.0005 |       66.49 |    49.24 |         69.77 |  1.69 |       3.28 |    40.22 |          230.33 | 78.35 |
| ResNet50 | R1       |        5 | 0.1  | 0.0005 |       71.08 |    49.21 |         70.31 |  4.47 |       4.4  |   137.76 |          340.48 |  8.67 |
| ResNet50 | R2       |        5 | 0.1  | 0      |       62.91 |    46.34 |         66.7  |  1.1  |       2.75 |    14.19 |          139.91 | 61.96 |
| ResNet50 | R1       |        5 | 0.1  | 0      |       66.58 |    45.86 |         66.3  |  3.3  |       4.13 |    44.35 |          226.85 | 28.25 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (1558 of 2484 pairs) | S3 (new type) (759 of 2484 pairs) | S2+S3 (test) (2317 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 88.3% (77-96) | 80.9% (53-94) | 85.9% (77-93) |
| Baseline: seen-class balanced accuracy | 89.3% (79-96) | 82.1% (56-95) | 87.0% (79-93) |
| Participation ratio | 51.7% (38-66) | 27.3% (13-42) | 43.7% (33-55) |
| Per-class participation ratio | 85.1% (75-92) | 73.3% (57-86) | 81.2% (73-88) |
| RankMe | 68.9% (56-80) | 65.1% (46-81) | 67.6% (57-78) |
| Numerical rank | 63.5% (50-76) | 51.8% (32-70) | 59.7% (49-70) |
| Per-class numerical rank | 75.1% (62-85) | 66.5% (39-84) | 72.3% (61-81) |
| NC1 | 32.6% (21-49) | 53.2% (37-74) | 39.4% (30-52) |
| Ceiling (truth from the other seeds) | 99.3% | 93.7% | 97.5% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (228 of 276 pairs) | S3 (new type) (178 of 276 pairs) | S2+S3 (test) (406 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 83.8% | 61.8% | 74.1% |
| Baseline: seen-class balanced accuracy | 82.9% | 61.8% | 73.6% |
| Participation ratio | 51.8% | 32.6% | 43.3% |
| Per-class participation ratio | 83.8% | 64.0% | 75.1% |
| RankMe | 68.9% | 61.8% | 65.8% |
| Numerical rank | 62.7% | 53.4% | 58.6% |
| Per-class numerical rank | 75.9% | 55.1% | 66.7% |
| NC1 | 34.6% | 55.1% | 43.6% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (38 pairs) | only epochs (172 pairs) | only learning rate (135 pairs) | only weight decay (52 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 81.6% | 96.2% | 93.3% | 86.5% |
| Baseline: seen-class balanced accuracy | 86.8% | 95.9% | 99.3% | 86.5% |
| Participation ratio | 63.2% | 62.8% | 17.0% | 82.7% |
| Per-class participation ratio | 86.8% | 86.6% | 80.0% | 55.8% |
| RankMe | 71.1% | 68.6% | 50.4% | 76.9% |
| Numerical rank | 68.4% | 71.5% | 35.6% | 78.8% |
| Per-class numerical rank | 76.3% | 80.5% | 56.3% | 80.8% |
| NC1 | 57.9% | 30.8% | 49.6% | 28.8% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 ResNet50 | S3 ResNet50 |
|---|---|---|
| Baseline: seen-class test accuracy | 2.30 | 6.68 |
| Baseline: seen-class balanced accuracy | 4.37 | 7.39 |
| Participation ratio | 2.30 | 5.99 |
| Per-class participation ratio | 6.04 | 5.99 |
| RankMe | 3.37 | 5.99 |
| Numerical rank | 3.37 | 5.99 |
| Per-class numerical rank | 4.37 | 5.99 |
| NC1 | 16.83 | 7.82 |
| Random pick (expected) | 7.09 | 4.92 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 ResNet50 | S3 ResNet50 |
|---|---|---|
| Baseline: seen-class test accuracy | +0.79 | +0.39 |
| Baseline: seen-class balanced accuracy | +0.79 | +0.39 |
| Participation ratio | +0.02 | -0.33 |
| Per-class participation ratio | +0.74 | +0.42 |
| RankMe | +0.42 | +0.36 |
| Numerical rank | +0.30 | +0.14 |
| Per-class numerical rank | +0.58 | +0.15 |
| NC1 | -0.39 | +0.06 |
