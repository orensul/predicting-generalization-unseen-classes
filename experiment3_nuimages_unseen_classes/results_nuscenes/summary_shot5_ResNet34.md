Dataset: nuscenes. Truth: shot5. Architectures: ResNet34. 144 encoders: S2 72, S3 72.
no S1 data

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch     |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:---------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S2      | ResNet34 |         72 |         24 |      71.38 |      86.44 |            47.13 |             58.5  |                  3.59 |               1.39 |
| S3      | ResNet34 |         72 |         24 |      42.8  |      75.81 |            46.49 |             57.69 |                  2.99 |               1.84 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch     | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:---------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| ResNet34 | R1       |       60 | 0.1  | 0      |       76.06 |    57.28 |         76.82 | 15.3  |      13.14 |   221.8  |          316.93 |  3.33 |
| ResNet34 | R1       |       20 | 0.01 | 0      |       77.35 |    55.97 |         75.63 | 10.28 |       8.02 |   201.47 |          326.82 |  2.5  |
| ResNet34 | R2       |       20 | 0.01 | 0      |       77.08 |    55.95 |         77.47 |  2.3  |       6.85 |   159.81 |          311.38 |  9.26 |
| ResNet34 | R1       |       20 | 0.01 | 0.0005 |       77.39 |    55.87 |         75.52 | 10.91 |       7.72 |   187.09 |          324.66 |  2.62 |
| ResNet34 | R2       |        5 | 0.01 | 0      |       71.46 |    54.99 |         75.82 |  5.06 |       6.13 |   146.67 |          311.55 |  7.73 |
| ResNet34 | R2       |        5 | 0.01 | 0.0005 |       71.47 |    54.99 |         75.62 |  5.43 |       6.12 |   150.09 |          314.33 | 15.23 |
| ResNet34 | R2       |       20 | 0.01 | 0.0005 |       77.27 |    54.99 |         77.61 |  4.22 |       6.74 |   162.88 |          316.02 |  4.4  |
| ResNet34 | R1       |        5 | 0.01 | 0.0005 |       73.48 |    54.75 |         75.07 |  6.36 |       5.24 |   151.48 |          317.81 |  4.12 |
| ResNet34 | R1       |        5 | 0.01 | 0      |       73.26 |    54.49 |         75.1  |  7.5  |       5.87 |   162.64 |          321.82 |  3.63 |
| ResNet34 | R1       |       60 | 0.01 | 0      |       78.2  |    54.29 |         76.87 | 13.78 |       9.19 |   208.97 |          327.86 |  2.43 |
| ResNet34 | R2       |       60 | 0.01 | 0      |       79.39 |    53.45 |         77.29 |  6.22 |       7.38 |   181.68 |          319.3  |  4.54 |
| ResNet34 | R1       |       20 | 0.1  | 0.0005 |       76.86 |    52.72 |         74.54 |  9.66 |       6.12 |   113.41 |          299.82 |  2.66 |
| ResNet34 | R1       |       60 | 0.01 | 0.0005 |       78.79 |    52.66 |         76.33 | 12.54 |       8.28 |   176.94 |          323.53 |  2.06 |
| ResNet34 | R2       |       60 | 0.1  | 0      |       77.95 |    52.24 |         77.16 |  4.91 |       7.65 |   120.23 |          255.86 |  7.51 |
| ResNet34 | R2       |       60 | 0.01 | 0.0005 |       79.91 |    52.02 |         77.31 |  9.27 |       6.82 |   167.77 |          321.49 |  1.99 |
| ResNet34 | R2       |       20 | 0.1  | 0.0005 |       76.49 |    51.89 |         75.5  |  7.56 |       5.4  |   115.89 |          283.5  |  3.7  |
| ResNet34 | R1       |       20 | 0.1  | 0      |       74.3  |    51.68 |         74.05 |  6.08 |       7.17 |   106.41 |          258.14 |  6.24 |
| ResNet34 | R2       |       60 | 0.1  | 0.0005 |       80.88 |    51.5  |         74.56 | 11.79 |       6.1  |   100.1  |          272.55 |  1.86 |
| ResNet34 | R1       |       60 | 0.1  | 0.0005 |       79.5  |    50.75 |         74.1  | 11.15 |       6.97 |    92.85 |          276.95 |  2.24 |
| ResNet34 | R2       |       20 | 0.1  | 0      |       73.44 |    50.24 |         74.11 |  4.12 |       5.56 |    71.22 |          219.66 | 25.44 |
| ResNet34 | R2       |        5 | 0.1  | 0.0005 |       64.42 |    49.54 |         70.22 |  2.26 |       3.6  |    43.39 |          191.3  | 21.35 |
| ResNet34 | R1       |        5 | 0.1  | 0.0005 |       66.41 |    48.87 |         69.8  |  3.56 |       3.8  |    53.02 |          205.17 | 14.83 |
| ResNet34 | R1       |        5 | 0.1  | 0      |       65.93 |    48.61 |         69.68 |  4.7  |       4.41 |    53.38 |          190.66 |  8.97 |
| ResNet34 | R2       |        5 | 0.1  | 0      |       60.23 |    47.23 |         66.62 |  2.52 |       3.79 |    30.65 |          166.04 | 10.11 |

## Selection accuracy, individual encoders: two versions, gap larger than seed noise

| Selector | S2 (random) (1061 of 2484 pairs) | S3 (new type) (761 of 2484 pairs) | S2+S3 (test) (1822 of 4968 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 92.7% (82-98) | 31.0% (9-56) | 67.0% (50-80) |
| Baseline: seen-class balanced accuracy | 95.1% (87-99) | 33.6% (12-59) | 69.4% (53-82) |
| Participation ratio | 79.9% (65-91) | 39.7% (17-62) | 63.1% (48-76) |
| Per-class participation ratio | 92.9% (82-99) | 62.5% (42-82) | 80.2% (68-90) |
| RankMe | 96.8% (93-99) | 78.2% (61-92) | 89.0% (81-95) |
| Numerical rank | 91.8% (81-97) | 78.1% (64-90) | 86.1% (77-92) |
| Per-class numerical rank | 96.2% (90-99) | 78.8% (63-92) | 88.9% (81-95) |
| NC1 | 15.1% (5-29) | 66.0% (47-82) | 36.3% (24-51) |
| Ceiling (truth from the other seeds) | 98.1% | 95.1% | 96.9% |

## Selection accuracy, settings averaged over 3 seeds: two versions

| Selector | S2 (random) (184 of 276 pairs) | S3 (new type) (150 of 276 pairs) | S2+S3 (test) (334 of 552 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 83.2% | 30.7% | 59.6% |
| Baseline: seen-class balanced accuracy | 85.9% | 34.0% | 62.6% |
| Participation ratio | 78.3% | 42.0% | 62.0% |
| Per-class participation ratio | 94.0% | 52.7% | 75.4% |
| RankMe | 97.8% | 74.0% | 87.1% |
| Numerical rank | 83.2% | 73.3% | 78.7% |
| Per-class numerical rank | 92.9% | 72.7% | 83.8% |
| NC1 | 12.0% | 61.3% | 34.1% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only recipe (R1 vs R2) (17 pairs) | only epochs (151 pairs) | only learning rate (96 pairs) | only weight decay (26 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 41.2% | 68.9% | 89.6% | 42.3% |
| Baseline: seen-class balanced accuracy | 52.9% | 68.9% | 90.6% | 42.3% |
| Participation ratio | 64.7% | 58.9% | 75.0% | 57.7% |
| Per-class participation ratio | 100.0% | 74.8% | 93.8% | 76.9% |
| RankMe | 88.2% | 75.5% | 100.0% | 84.6% |
| Numerical rank | 88.2% | 77.2% | 91.1% | 84.6% |
| Per-class numerical rank | 94.1% | 77.2% | 93.8% | 88.5% |
| NC1 | 64.7% | 34.4% | 29.2% | 65.4% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S2 ResNet34 | S3 ResNet34 |
|---|---|---|
| Baseline: seen-class test accuracy | 3.18 | 10.00 |
| Baseline: seen-class balanced accuracy | 1.12 | 10.00 |
| Participation ratio | 0.00 | 0.00 |
| Per-class participation ratio | 1.63 | 0.00 |
| RankMe | 0.00 | 0.00 |
| Numerical rank | 0.16 | 4.09 |
| Per-class numerical rank | 1.12 | 7.61 |
| NC1 | 11.37 | 7.22 |
| Random pick (expected) | 4.15 | 6.46 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S2 ResNet34 | S3 ResNet34 |
|---|---|---|
| Baseline: seen-class test accuracy | +0.73 | -0.39 |
| Baseline: seen-class balanced accuracy | +0.77 | -0.35 |
| Participation ratio | +0.55 | -0.17 |
| Per-class participation ratio | +0.86 | +0.01 |
| RankMe | +0.90 | +0.39 |
| Numerical rank | +0.69 | +0.52 |
| Per-class numerical rank | +0.80 | +0.37 |
| NC1 | -0.73 | +0.28 |
