Dataset: nuscenes. Truth: shot5. Architectures: ResNet18, VGG16, ViT-S. 324 encoders: S1 108, S2 108, S3 108.
NC1 sign fitted on S1: lower is better (S1 accuracy with 'higher': 16.2%)

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch     |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:---------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S1      | ResNet18 |         36 |         12 |      64.89 |      80.74 |            53.67 |             59.22 |                  2.14 |               1.54 |
| S1      | VGG16    |         36 |         12 |      48.82 |      83.74 |            44.3  |             60.92 |                  5.6  |               1.9  |
| S1      | ViT-S    |         36 |         12 |      21.66 |      71.39 |            29.56 |             53.93 |                  8.99 |               7.28 |
| S2      | ResNet18 |         36 |         12 |      77.14 |      85.77 |            50.58 |             60.85 |                  3.41 |               1.2  |
| S2      | VGG16    |         36 |         12 |      68.3  |      86.94 |            44.06 |             64.95 |                  6.7  |               2.03 |
| S2      | ViT-S    |         36 |         12 |      32.26 |      80.66 |            34.04 |             53.85 |                  6.64 |               3.54 |
| S3      | ResNet18 |         36 |         12 |      60.58 |      74.7  |            45.3  |             59.69 |                  4.32 |               1.43 |
| S3      | VGG16    |         36 |         12 |      18.58 |      78.19 |            37.14 |             54.19 |                  4.71 |               3.65 |
| S3      | ViT-S    |         36 |         12 |      17.94 |      65.73 |            29.82 |             61.63 |                 11.04 |               5.92 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch     | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:---------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| ResNet18 | R1       |       20 | 0.01 | 0      |       77.49 |    59.68 |         78.72 | 14.63 |      11.22 |   244.7  |          330.82 |  2.26 |
| ResNet18 | R1       |       20 | 0.01 | 0.0005 |       78.01 |    59.17 |         79.29 | 14.08 |      10.75 |   233.65 |          330.03 |  2.21 |
| ResNet18 | R1       |        5 | 0.01 | 0      |       74.26 |    58.42 |         77.61 |  7.83 |       7.9  |   209.94 |          328.19 |  2.7  |
| ResNet18 | R1       |        5 | 0.01 | 0.0005 |       73.94 |    58.24 |         77.76 |  8.08 |       7.63 |   206.92 |          327.79 |  2.62 |
| ResNet18 | R1       |       60 | 0.01 | 0      |       78.27 |    58.05 |         79.36 | 18.79 |      13.55 |   254.7  |          331.54 |  2.13 |
| ResNet18 | R1       |       20 | 0.1  | 0      |       75.89 |    57.85 |         77.7  | 12.93 |      10.11 |   207.12 |          319.29 |  2.69 |
| ResNet18 | R1       |       60 | 0.1  | 0      |       77.22 |    57.05 |         77.07 | 23.3  |      15.45 |   271.25 |          329.41 |  1.95 |
| ResNet18 | R1       |       60 | 0.01 | 0.0005 |       78.74 |    55.19 |         79.45 | 16.08 |      12.08 |   232.74 |          330.19 |  2.04 |
| ResNet18 | R1       |       20 | 0.1  | 0.0005 |       78    |    54.92 |         74.66 | 10.88 |       6.83 |   136.04 |          311.22 |  2.12 |
| ResNet18 | R1       |        5 | 0.1  | 0.0005 |       70.83 |    52.37 |         74.06 |  6.24 |       5.2  |   114.24 |          289.02 |  4.8  |
| ResNet18 | R1       |        5 | 0.1  | 0      |       69.51 |    50.93 |         71.8  |  4.39 |       5.02 |   102.91 |          267.69 | 10.36 |
| ResNet18 | R1       |       60 | 0.1  | 0.0005 |       79.63 |    50.05 |         73.11 | 11.36 |       7.12 |   103.32 |          293.42 |  2.17 |
| VGG16    | R1       |       20 | 0.01 | 0      |       79.22 |    58.41 |         80.18 | 10.95 |       8.5  |   635.17 |          336.16 |  2    |
| VGG16    | R1       |       20 | 0.01 | 0.0005 |       79.92 |    58.03 |         80.18 | 11.79 |       8.55 |   661.87 |          336.18 |  2.01 |
| VGG16    | R1       |       60 | 0.01 | 0      |       80.87 |    57.78 |         79.96 | 15.5  |      11.75 |   790.33 |          336.4  |  1.69 |
| VGG16    | R1       |       60 | 0.01 | 0.0005 |       81.33 |    57.45 |         80.23 | 14.62 |      11.49 |   747.77 |          336.41 |  1.53 |
| VGG16    | R1       |       60 | 0.1  | 0      |       77.51 |    53    |         71.74 |  8.82 |       6.14 |    40.09 |           84.38 |  3.18 |
| VGG16    | R1       |        5 | 0.01 | 0.0005 |       72.62 |    52.5  |         76.07 |  4.45 |       4.44 |   302.36 |          328.6  |  3.87 |
| VGG16    | R1       |       60 | 0.1  | 0.0005 |       82.4  |    52.35 |         75.43 | 11.23 |       7.37 |   156.64 |          313.39 |  1.62 |
| VGG16    | R1       |       20 | 0.1  | 0.0005 |       79.51 |    52.14 |         74.13 |  7.84 |       5.48 |    92.86 |          238.01 |  2.09 |
| VGG16    | R1       |        5 | 0.01 | 0      |       71.67 |    51.92 |         74.49 |  4.09 |       4.12 |   258.92 |          304.9  |  6.97 |
| VGG16    | R1       |       20 | 0.1  | 0      |       72.39 |    48.95 |         65.39 |  5.9  |       4.5  |    33.08 |           92.06 |  4.18 |
| VGG16    | R1       |        5 | 0.1  | 0.0005 |       59.27 |    45.28 |         59.99 |  3.9  |       3.66 |    27.81 |          103.05 |  6.06 |
| VGG16    | R1       |        5 | 0.1  | 0      |       52.41 |    40.6  |         51.1  |  3.35 |       2.98 |    18.48 |           72.81 | 10.84 |
| ViT-S    | R1       |       20 | 0.01 | 0      |       68.83 |    57.36 |         75.03 | 23.45 |      20.81 |   235.41 |          275.13 |  3.73 |
| ViT-S    | R1       |       20 | 0.01 | 0.0005 |       68.78 |    57.24 |         75.27 | 19.32 |      18.59 |   212.12 |          275.07 |  3.85 |
| ViT-S    | R1       |       60 | 0.01 | 0.0005 |       72.32 |    54.81 |         75.89 | 17.14 |      19.92 |   206.85 |          275.08 |  3.05 |
| ViT-S    | R1       |        5 | 0.01 | 0      |       61.37 |    54.18 |         71.95 |  9.28 |      11    |   172.93 |          274.75 |  6.52 |
| ViT-S    | R1       |        5 | 0.01 | 0.0005 |       61.09 |    54    |         71.9  |  8.92 |      10.64 |   164.61 |          274.59 |  6.85 |
| ViT-S    | R1       |       60 | 0.01 | 0      |       70.83 |    53.89 |         74.28 | 34.59 |      32.51 |   272.46 |          275.13 |  2.47 |
| ViT-S    | R1       |       60 | 0.1  | 0.0005 |       65.62 |    52.65 |         70.1  |  5.82 |       8.1  |    24.32 |           63.83 |  7.83 |
| ViT-S    | R1       |       20 | 0.1  | 0.0005 |       58.95 |    48.65 |         65.25 |  3.85 |       5.12 |    15.46 |           52.98 |  5.27 |
| ViT-S    | R1       |       60 | 0.1  | 0      |       53.94 |    43.3  |         58.27 |  8.95 |       8.47 |    82.07 |          186.82 | 16.24 |
| ViT-S    | R1       |       20 | 0.1  | 0      |       49.1  |    40.09 |         55.26 |  2.49 |       3.04 |    18.66 |          104.23 |  4.67 |
| ViT-S    | R1       |        5 | 0.1  | 0.0005 |       44.86 |    38.56 |         51.98 |  1.61 |       1.77 |     6.62 |           42.23 |  2.04 |
| ViT-S    | R1       |        5 | 0.1  | 0      |       36.42 |    31.93 |         43.82 |  1.95 |       1.9  |     7.19 |           77.93 | 17.7  |

## Selection accuracy, individual encoders: two versions of the same architecture, gap larger than seed noise

| Selector | S1 (dev) (619 of 1782 pairs) | S2 (random) (795 of 1782 pairs) | S3 (new type) (579 of 1782 pairs) | S2+S3 (test) (1374 of 3564 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 88.0% (68-99) | 91.1% (77-99) | 61.5% (29-94) | 78.6% (60-94) |
| Baseline: seen-class balanced accuracy | 87.4% (69-98) | 93.6% (83-100) | 62.9% (31-94) | 80.6% (63-95) |
| Participation ratio | 94.8% (87-99) | 97.4% (94-100) | 73.4% (51-92) | 87.3% (75-96) |
| Per-class participation ratio | 98.1% (92-100) | 98.7% (96-100) | 80.7% (61-96) | 91.1% (82-98) |
| RankMe | 99.0% (97-100) | 94.8% (89-99) | 85.5% (66-98) | 90.9% (82-97) |
| Numerical rank | 95.2% (89-99) | 88.4% (78-95) | 75.7% (63-90) | 83.0% (74-91) |
| Per-class numerical rank | 97.9% (94-100) | 95.8% (90-100) | 80.4% (62-94) | 89.3% (79-96) |
| NC1 (lower) | 83.8% (64-96) | 91.7% (80-98) | 49.4% (24-80) | 73.9% (58-88) |
| Ceiling (truth from the other seeds) | 96.3% | 99.0% | 97.4% | 98.3% |

## Selection accuracy, individual encoders, ResNet18 only

| Selector | S1 (dev) (149 of 594 pairs) | S2 (random) (292 of 594 pairs) | S3 (new type) (320 of 594 pairs) | S2+S3 (test) (612 of 1188 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 70.5% (10-100) | 83.4% (44-99) | 30.6% (1-79) | 55.8% (29-82) |
| Baseline: seen-class balanced accuracy | 71.8% (20-100) | 87.0% (57-100) | 33.1% (3-80) | 58.8% (33-84) |
| Participation ratio | 89.9% (64-100) | 94.5% (86-99) | 55.0% (25-83) | 73.9% (56-89) |
| Per-class participation ratio | 94.0% (70-100) | 96.9% (88-100) | 67.2% (37-91) | 81.4% (66-94) |
| RankMe | 98.7% (94-100) | 94.9% (86-100) | 75.9% (41-95) | 85.0% (68-96) |
| Numerical rank | 90.3% (68-100) | 80.7% (50-94) | 67.3% (48-83) | 73.7% (60-84) |
| Per-class numerical rank | 100.0% (100-100) | 99.7% (98-100) | 74.5% (41-95) | 86.5% (70-97) |
| NC1 (lower) | 69.8% (3-100) | 95.5% (86-99) | 33.1% (4-77) | 62.9% (41-86) |
| Ceiling (truth from the other seeds) | 94.0% | 99.0% | 98.4% | 98.7% |

## Selection accuracy, individual encoders, VGG16 only

| Selector | S1 (dev) (302 of 594 pairs) | S2 (random) (356 of 594 pairs) | S3 (new type) (55 of 594 pairs) | S2+S3 (test) (411 of 1188 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 90.1% (58-100) | 93.8% (77-100) | 98.2% (70-100) | 94.4% (81-100) |
| Baseline: seen-class balanced accuracy | 88.1% (56-99) | 96.3% (82-100) | 98.2% (70-100) | 96.6% (86-100) |
| Participation ratio | 94.4% (80-100) | 98.6% (95-100) | 94.5% (60-100) | 98.1% (95-100) |
| Per-class participation ratio | 99.0% (95-100) | 99.7% (99-100) | 96.4% (60-100) | 99.3% (97-100) |
| RankMe | 98.7% (96-100) | 92.7% (82-99) | 100.0% (100-100) | 93.7% (85-99) |
| Numerical rank | 97.4% (93-100) | 90.2% (77-99) | 98.2% (94-100) | 91.2% (80-99) |
| Per-class numerical rank | 97.4% (93-100) | 91.3% (79-99) | 100.0% (100-100) | 92.5% (82-99) |
| NC1 (lower) | 88.4% (60-99) | 97.8% (93-100) | 100.0% (100-100) | 98.1% (95-100) |
| Ceiling (truth from the other seeds) | 99.7% | 99.7% | 100.0% | 99.8% |

## Selection accuracy, individual encoders, ViT-S only

| Selector | S1 (dev) (168 of 594 pairs) | S2 (random) (147 of 594 pairs) | S3 (new type) (204 of 594 pairs) | S2+S3 (test) (351 of 1188 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) |
| Baseline: seen-class balanced accuracy | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) |
| Participation ratio | 100.0% (100-100) | 100.0% (100-100) | 96.6% (89-100) | 98.0% (94-100) |
| Per-class participation ratio | 100.0% (100-100) | 100.0% (100-100) | 97.5% (94-100) | 98.6% (96-100) |
| RankMe | 100.0% (100-100) | 100.0% (100-100) | 96.6% (89-100) | 98.0% (93-100) |
| Numerical rank | 95.8% (86-100) | 99.3% (97-100) | 82.8% (59-100) | 89.7% (72-100) |
| Per-class numerical rank | 97.0% (89-100) | 99.3% (97-100) | 84.3% (65-100) | 90.6% (76-100) |
| NC1 (lower) | 88.1% (69-100) | 69.4% (39-100) | 61.3% (7-96) | 64.7% (40-86) |
| Ceiling (truth from the other seeds) | 92.3% | 97.3% | 95.1% | 96.0% |

## Selection accuracy, individual encoders: one version of each architecture (different architectures)

| Selector | S1 (dev) (1149 of 3888 pairs) | S2 (random) (2205 of 3888 pairs) | S3 (new type) (1275 of 3888 pairs) | S2+S3 (test) (3480 of 7776 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 92.4% (80-99) | 98.0% (94-100) | 72.2% (46-88) | 88.6% (81-95) |
| Baseline: seen-class balanced accuracy | 92.3% (80-99) | 97.4% (93-100) | 75.0% (50-90) | 89.2% (81-95) |
| Participation ratio | 96.0% (90-99) | 84.1% (71-93) | 86.7% (72-95) | 85.1% (76-92) |
| Per-class participation ratio | 98.1% (94-100) | 75.2% (59-87) | 96.0% (91-99) | 82.8% (73-91) |
| RankMe | 99.5% (98-100) | 90.8% (81-97) | 91.8% (81-97) | 91.1% (84-96) |
| Numerical rank | 98.3% (96-100) | 92.3% (84-99) | 76.1% (54-88) | 86.4% (77-93) |
| Per-class numerical rank | 97.8% (95-100) | 92.2% (84-98) | 84.1% (69-93) | 89.2% (82-95) |
| NC1 (lower) | 91.5% (80-98) | 88.3% (78-98) | 60.0% (38-78) | 78.0% (69-86) |
| Ceiling (truth from the other seeds) | 98.3% | 99.9% | 99.1% | 99.6% |

## Selection accuracy, settings averaged over 3 seeds: two versions of the same architecture

| Selector | S1 (dev) (115 of 198 pairs) | S2 (random) (157 of 198 pairs) | S3 (new type) (132 of 198 pairs) | S2+S3 (test) (289 of 396 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 77.4% | 87.3% | 57.6% | 73.7% |
| Baseline: seen-class balanced accuracy | 77.4% | 87.3% | 59.8% | 74.7% |
| Participation ratio | 87.0% | 94.9% | 66.7% | 82.0% |
| Per-class participation ratio | 93.0% | 93.6% | 71.2% | 83.4% |
| RankMe | 93.9% | 92.4% | 79.5% | 86.5% |
| Numerical rank | 90.4% | 83.1% | 76.1% | 79.9% |
| Per-class numerical rank | 92.2% | 92.4% | 72.3% | 83.2% |
| NC1 (lower) | 72.2% | 87.9% | 46.2% | 68.9% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only epochs (218 pairs) | only learning rate (152 pairs) | only weight decay (53 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 78.4% | 86.2% | 47.2% |
| Baseline: seen-class balanced accuracy | 80.7% | 85.5% | 56.6% |
| Participation ratio | 78.0% | 93.4% | 92.5% |
| Per-class participation ratio | 78.4% | 98.7% | 94.3% |
| RankMe | 79.4% | 99.3% | 94.3% |
| Numerical rank | 78.0% | 90.5% | 54.7% |
| Per-class numerical rank | 78.0% | 100.0% | 81.1% |
| NC1 (lower) | 74.3% | 78.9% | 52.8% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S1 ResNet18 | S1 VGG16 | S1 ViT-S | S2 ResNet18 | S2 VGG16 | S2 ViT-S | S3 ResNet18 | S3 VGG16 | S3 ViT-S |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: seen-class test accuracy | 5.42 | 6.89 | 3.05 | 6.04 | 7.03 | 0.00 | 14.39 | 7.41 | 5.84 |
| Baseline: seen-class balanced accuracy | 5.42 | 6.89 | 3.05 | 6.04 | 7.03 | 0.00 | 14.39 | 7.41 | 5.84 |
| Participation ratio | 0.00 | 0.01 | 3.34 | 2.30 | 0.00 | 1.10 | 4.14 | 2.63 | 6.59 |
| Per-class participation ratio | 0.00 | 0.01 | 3.34 | 2.30 | 0.00 | 1.10 | 4.14 | 3.58 | 6.59 |
| RankMe | 0.00 | 0.00 | 3.34 | 2.30 | 0.00 | 1.10 | 4.14 | 3.58 | 6.59 |
| Numerical rank | 1.17 | 0.01 | 0.19 | 0.00 | 2.41 | 0.75 | 1.18 | 0.00 | 0.00 |
| Per-class numerical rank | 0.25 | 0.01 | 3.34 | 0.26 | 0.00 | 0.75 | 4.18 | 2.63 | 0.00 |
| NC1 | 5.42 | 6.89 | 3.34 | 2.30 | 1.62 | 1.10 | 6.63 | 7.41 | 20.75 |
| Random pick (expected) | 2.28 | 6.29 | 8.04 | 3.87 | 8.66 | 6.93 | 4.68 | 5.75 | 10.77 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S1 ResNet18 | S1 VGG16 | S1 ViT-S | S2 ResNet18 | S2 VGG16 | S2 ViT-S | S3 ResNet18 | S3 VGG16 | S3 ViT-S |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: seen-class test accuracy | +0.37 | +0.73 | +0.73 | +0.48 | +0.90 | +0.94 | -0.38 | +0.42 | +0.72 |
| Baseline: seen-class balanced accuracy | +0.44 | +0.73 | +0.71 | +0.52 | +0.92 | +0.95 | -0.33 | +0.47 | +0.70 |
| Participation ratio | +0.73 | +0.84 | +0.77 | +0.80 | +0.97 | +0.93 | +0.06 | +0.45 | +0.72 |
| Per-class participation ratio | +0.88 | +0.94 | +0.71 | +0.77 | +0.99 | +0.94 | +0.30 | +0.61 | +0.71 |
| RankMe | +0.94 | +0.99 | +0.69 | +0.88 | +0.87 | +0.90 | +0.39 | +0.85 | +0.69 |
| Numerical rank | +0.82 | +0.98 | +0.74 | +0.75 | +0.75 | +0.85 | +0.48 | +0.86 | +0.62 |
| Per-class numerical rank | +0.78 | +0.97 | +0.62 | +0.96 | +0.77 | +0.93 | +0.32 | +0.78 | +0.55 |
| NC1 | -0.32 | -0.72 | -0.51 | -0.87 | -0.94 | -0.62 | +0.34 | -0.42 | -0.03 |
