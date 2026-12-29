Dataset: nuscenes. Truth: shot5. Architectures: ResNet50. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch     |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:---------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | ResNet50 |         72 |         24 |      57.58 |      86.1  |            43.89 |             58.84 |                  4.8  |               1.38 |
| S3      | ResNet50 |         72 |         24 |      39.92 |      75.27 |            43.49 |             57.06 |                  3.89 |               2.21 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch     | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:---------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| ResNet50 | R1       |       60 | 0.01 | 0      |       76.31 |    57.38 |         78.13 |  2.04 |      14.13 |   730.54 |          334.51 |  7.34 |
| ResNet50 | R1       |       20 | 0.01 | 0.0005 |       75.63 |    57.25 |         75.75 |  4.09 |       9.26 |   335.6  |          265.85 | 24.45 |
| ResNet50 | R1       |       20 | 0.01 | 0      |       75.64 |    57.18 |         76.19 |  2.38 |      10.56 |   485.63 |          283.33 | 36.05 |
| ResNet50 | R2       |       20 | 0.01 | 0      |       73.58 |    56.09 |         76.1  |  1.01 |       6    |    60.7  |          224.77 | 20.02 |
| ResNet50 | R1       |       60 | 0.01 | 0.0005 |       77.6  |    56.02 |         78.37 | 13.07 |      11.39 |   764.1  |          330.46 |  6.12 |
| ResNet50 | R2       |       60 | 0.01 | 0      |       77.82 |    56.02 |         79.41 |  1.39 |       7.28 |   197.3  |          278.46 |  7.3  |
| ResNet50 | R2       |       60 | 0.01 | 0.0005 |       77.92 |    54.83 |         79.73 |  1.01 |       5.85 |    97.92 |          266.78 |  4.69 |
| ResNet50 | R1       |        5 | 0.01 | 0      |       70.41 |    54.67 |         74.38 |  1.13 |       7.17 |   191.78 |          293.08 | 15.92 |
| ResNet50 | R2       |       20 | 0.01 | 0.0005 |       74.24 |    54.6  |         77.52 |  1    |       5.96 |    17.15 |          217.48 | 18.8  |
| ResNet50 | R2       |        5 | 0.01 | 0.0005 |       67.17 |    54.52 |         74.59 |  1.01 |       6.15 |    43.06 |          209.69 | 11.79 |
| ResNet50 | R1       |        5 | 0.01 | 0.0005 |       71.05 |    54.39 |         75    |  1.39 |       6.25 |   186.38 |          235.04 | 54.44 |
| ResNet50 | R1       |       20 | 0.1  | 0.0005 |       75.43 |    54.37 |         75.96 |  8.03 |       6.16 |   302.46 |          309.45 |  7.56 |
| ResNet50 | R2       |        5 | 0.01 | 0      |       67.05 |    54.11 |         74.43 |  1    |       5.65 |    20.38 |          194.77 | 26.15 |
| ResNet50 | R1       |       60 | 0.1  | 0.0005 |       79.21 |    54.08 |         77.5  |  9.91 |       6.11 |   149.26 |          328.62 |  2.46 |
| ResNet50 | R1       |       60 | 0.1  | 0      |       74.56 |    53.53 |         76.15 |  2.3  |      10.29 |   211.29 |          278.12 | 18.29 |
| ResNet50 | R2       |       60 | 0.1  | 0.0005 |       80.36 |    53.01 |         78.62 | 10.39 |       5.94 |   152.59 |          326.64 |  2.35 |
| ResNet50 | R2       |       20 | 0.1  | 0.0005 |       75.1  |    52.72 |         76.95 |  3.08 |       4.49 |   172.77 |          282.84 |  7.96 |
| ResNet50 | R2       |       60 | 0.1  | 0      |       74.83 |    51.89 |         75.88 |  1.01 |       6.87 |    44.3  |          233.67 |  3.83 |
| ResNet50 | R1       |       20 | 0.1  | 0      |       70.58 |    49.56 |         71.17 |  3.06 |       6.56 |   113.75 |          264.9  | 21.57 |
| ResNet50 | R2       |       20 | 0.1  | 0      |       68.44 |    49.36 |         69.32 |  1.63 |       4.29 |    31.1  |          201.56 | 16.31 |
| ResNet50 | R1       |        5 | 0.1  | 0.0005 |       62.64 |    46.29 |         67.16 |  2.84 |       3.94 |    60.84 |          241.19 | 11.73 |
| ResNet50 | R1       |        5 | 0.1  | 0      |       60.04 |    45.77 |         65.16 |  1.38 |       3.25 |    31.04 |          170.93 | 40.71 |
| ResNet50 | R2       |        5 | 0.1  | 0.0005 |       56.89 |    44.62 |         61.51 |  2.33 |       3.21 |    34.35 |          175.68 | 45.09 |
| ResNet50 | R2       |        5 | 0.1  | 0      |       53.6  |    43.69 |         60.62 |  1.36 |       2.98 |    17.36 |          146.47 | 13.59 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (1400 of 2484 pairs) | S3 (new type) (769 of 2484 pairs) | S2+S3 (test) (2169 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 94.6% (88-98) | 82.6% (53-97) | 90.3% (82-96) |
| Baseline: seen-class balanced accuracy | 95.0% (88-99) | 83.6% (54-98) | 91.0% (83-97) |
| Participation ratio | 59.9% (43-76) | 21.5% (11-34) | 46.3% (35-58) |
| Per-class participation ratio | 87.2% (72-96) | 77.0% (60-87) | 83.6% (72-91) |
| RankMe | 73.5% (60-86) | 57.0% (38-71) | 67.6% (58-77) |
| Numerical rank | 70.3% (56-85) | 43.4% (25-59) | 60.8% (50-72) |
| Per-class numerical rank | 83.0% (69-92) | 64.4% (39-80) | 76.4% (65-85) |
| NC1 | 32.6% (19-48) | 55.0% (38-73) | 40.5% (29-52) |
| Ceiling (truth from the other seeds) | 98.9% | 95.7% | 97.7% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (215 of 276 pairs) | S3 (new type) (164 of 276 pairs) | S2+S3 (test) (379 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 91.6% | 67.7% | 81.3% |
| Baseline: seen-class balanced accuracy | 91.6% | 68.3% | 81.5% |
| Participation ratio | 57.2% | 28.7% | 44.9% |
| Per-class participation ratio | 82.3% | 71.3% | 77.6% |
| RankMe | 73.5% | 58.5% | 67.0% |
| Numerical rank | 68.4% | 48.2% | 59.6% |
| Per-class numerical rank | 82.8% | 57.3% | 71.8% |
| NC1 | 23.7% | 59.8% | 39.3% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (18 pairs) | only epochs (169 pairs) | only learning rate (125 pairs) | only weight decay (30 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 72.2% | 96.4% | 96.0% | 86.7% |
| Baseline: seen-class balanced accuracy | 100.0% | 96.4% | 97.6% | 86.7% |
| Participation ratio | 61.1% | 62.7% | 24.0% | 73.3% |
| Per-class participation ratio | 88.9% | 85.2% | 87.2% | 26.7% |
| RankMe | 77.8% | 73.4% | 60.8% | 63.3% |
| Numerical rank | 72.2% | 71.0% | 52.8% | 63.3% |
| Per-class numerical rank | 77.8% | 79.9% | 72.4% | 73.3% |
| NC1 | 66.7% | 24.3% | 48.8% | 40.0% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 ResNet50 | S3 ResNet50 |
|---|---|---|
| Baseline: seen-class test accuracy | 2.93 | 6.96 |
| Baseline: seen-class balanced accuracy | 2.93 | 6.96 |
| Participation ratio | 0.00 | 6.96 |
| Per-class participation ratio | 0.35 | 0.79 |
| RankMe | 0.00 | 0.79 |
| Numerical rank | 0.00 | 0.79 |
| Per-class numerical rank | 0.00 | 0.79 |
| NC1 | 14.75 | 2.13 |
| Random pick (expected) | 6.06 | 4.35 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 ResNet50 | S3 ResNet50 |
|---|---|---|
| Baseline: seen-class test accuracy | +0.85 | +0.27 |
| Baseline: seen-class balanced accuracy | +0.82 | +0.30 |
| Participation ratio | +0.18 | -0.54 |
| Per-class participation ratio | +0.68 | +0.37 |
| RankMe | +0.53 | +0.11 |
| Numerical rank | +0.43 | -0.11 |
| Per-class numerical rank | +0.70 | +0.09 |
| NC1 | -0.61 | +0.29 |
