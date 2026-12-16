Dataset: nuimages. Truth: shot5. Architectures: ResNet18, VGG16, ViT-S. 323 encoders: S1 108, S2 108, S3 107.
NC1 sign fitted on S1: lower is better (S1 accuracy with 'higher': 31.9%)

## Spread of the encoders (unseen-class accuracy, per split and architecture)

| split   | arch     |   encoders |   settings |   seen_min |   seen_max |   lowest_setting |   highest_setting |   sd_between_settings |   sd_between_seeds |
|:--------|:---------|-----------:|-----------:|-----------:|-----------:|-----------------:|------------------:|----------------------:|-------------------:|
| S1      | ResNet18 |         36 |         12 |      78.09 |      90.05 |            63.59 |             73.31 |                  3.07 |               0.9  |
| S1      | VGG16    |         36 |         12 |      30.11 |      91.77 |            50.01 |             76.34 |                  8.33 |               5.68 |
| S1      | ViT-S    |         36 |         12 |      38.4  |      83.78 |            40.04 |             68.74 |                  9.59 |               3.27 |
| S2      | ResNet18 |         36 |         12 |      80.95 |      92.46 |            54.22 |             64.79 |                  3.31 |               1.09 |
| S2      | VGG16    |         36 |         12 |      65.34 |      93.47 |            44.53 |             66.92 |                  7.24 |               1.91 |
| S2      | ViT-S    |         36 |         12 |      41.11 |      87.96 |            33.73 |             57.77 |                  7.85 |               3.76 |
| S3      | ResNet18 |         36 |         12 |      69.14 |      86.44 |            50.41 |             62.17 |                  3.2  |               1.28 |
| S3      | VGG16    |         36 |         12 |      16.95 |      89.03 |            36.94 |             56.8  |                  7.05 |               5.54 |
| S3      | ViT-S    |         35 |         12 |      19.22 |      80.26 |            36.9  |             62.68 |                 10.11 |               5.08 |

## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture

| arch     | recipe   |   epochs |   lr |     wd |   seen_test |   unseen |   unseen_full |    PR |   PR_class |   RankMe |   NumRank_class |   NC1 |
|:---------|:---------|---------:|-----:|-------:|------------:|---------:|--------------:|------:|-----------:|---------:|----------------:|------:|
| ResNet18 | R1       |       20 | 0.01 | 0      |       87.24 |    62.63 |         82.13 | 10.88 |       9.34 |   236.2  |          401.6  |  0.99 |
| ResNet18 | R1       |       20 | 0.01 | 0.0005 |       87.38 |    61.89 |         82.38 | 12.03 |       9.09 |   222.53 |          401.17 |  0.91 |
| ResNet18 | R1       |       60 | 0.1  | 0      |       87.01 |    61.76 |         82.44 | 21.75 |      18.2  |   279.05 |          402.88 |  0.9  |
| ResNet18 | R1       |       20 | 0.1  | 0      |       85.77 |    61    |         81.04 | 12.8  |      10.46 |   213.05 |          392.21 |  1.06 |
| ResNet18 | R1       |       60 | 0.01 | 0      |       87.88 |    60.83 |         83.12 | 17.44 |      14.99 |   259.27 |          404    |  0.94 |
| ResNet18 | R1       |        5 | 0.01 | 0.0005 |       83    |    60.51 |         80.25 |  7.28 |       7.46 |   201.31 |          398.95 |  1.22 |
| ResNet18 | R1       |        5 | 0.01 | 0      |       82.94 |    60.04 |         80.67 |  7.11 |       7.58 |   205.71 |          399.56 |  1.2  |
| ResNet18 | R1       |       60 | 0.01 | 0.0005 |       88.16 |    58.51 |         82.19 | 15.09 |      13.85 |   228.76 |          402.58 |  0.75 |
| ResNet18 | R1       |       20 | 0.1  | 0.0005 |       87.76 |    57.86 |         80.53 | 10.26 |       6.43 |   122.37 |          377.91 |  0.65 |
| ResNet18 | R1       |        5 | 0.1  | 0.0005 |       79.13 |    57.29 |         77.46 |  8    |       6.47 |   135.89 |          378.06 |  1.91 |
| ResNet18 | R1       |        5 | 0.1  | 0      |       78.23 |    56.77 |         76.95 |  8.56 |       7.21 |   148.18 |          372.63 |  2.15 |
| ResNet18 | R1       |       60 | 0.1  | 0.0005 |       89.22 |    53.33 |         78.65 | 10.77 |       8.39 |    98.87 |          362.33 |  0.58 |
| VGG16    | R1       |       60 | 0.01 | 0      |       90.08 |    61.85 |         83.92 | 14.84 |      13.47 |   812.67 |          406.91 |  0.74 |
| VGG16    | R1       |       20 | 0.01 | 0.0005 |       89.44 |    61.35 |         83.27 |  8.83 |       7.5  |   569.23 |          406.91 |  0.92 |
| VGG16    | R1       |       20 | 0.01 | 0      |       89.28 |    61.03 |         83.34 |  7.5  |       7.56 |   546.95 |          405.78 |  0.95 |
| VGG16    | R1       |       60 | 0.01 | 0.0005 |       90.72 |    60.99 |         83.36 | 14.6  |      13.48 |   744.66 |          406.91 |  0.57 |
| VGG16    | R1       |        5 | 0.01 | 0      |       81.89 |    56.36 |         78.56 |  4.15 |       5.15 |   293.76 |          396.56 |  2.64 |
| VGG16    | R1       |        5 | 0.01 | 0.0005 |       82.29 |    55.5  |         79.08 |  4.39 |       5.23 |   298.65 |          398.61 |  2.23 |
| VGG16    | R1       |       60 | 0.1  | 0.0005 |       91.06 |    54.87 |         79.25 | 11.82 |       9.41 |   175.28 |          393.41 |  0.46 |
| VGG16    | R1       |       20 | 0.1  | 0.0005 |       88.14 |    54.36 |         77.57 |  9.09 |       5.84 |   128.31 |          347.53 |  1.12 |
| VGG16    | R1       |       20 | 0.1  | 0      |       82.08 |    53.66 |         71.17 |  7.2  |       5.53 |    50.98 |          155.2  |  3.19 |
| VGG16    | R1       |       60 | 0.1  | 0      |       88.08 |    53.06 |         72.11 |  8.32 |       5.54 |    40.8  |          114.12 |  0.98 |
| VGG16    | R1       |        5 | 0.1  | 0.0005 |       57.84 |    43.06 |         58.22 |  4.17 |       3.78 |    31.25 |          141.46 | 18.27 |
| VGG16    | R1       |        5 | 0.1  | 0      |       55.13 |    40.73 |         52.21 |  3.34 |       2.93 |    16.74 |           78.66 | 12.57 |
| ViT-S    | R1       |       60 | 0.01 | 0.0005 |       83.63 |    58.73 |         80.31 | 14.69 |      21.67 |   180.69 |          329.85 |  1.28 |
| ViT-S    | R1       |       20 | 0.01 | 0      |       79.76 |    58.66 |         77.85 | 17.92 |      21.29 |   219.86 |          330.08 |  2.06 |
| ViT-S    | R1       |       20 | 0.01 | 0.0005 |       79.33 |    58.35 |         77.62 | 15.36 |      18.77 |   190.76 |          329.96 |  2.15 |
| ViT-S    | R1       |       60 | 0.01 | 0      |       82.91 |    57.04 |         78.67 | 30.1  |      39.62 |   270.13 |          330.17 |  1.19 |
| ViT-S    | R1       |        5 | 0.01 | 0      |       69.38 |    56.02 |         73.9  |  9.78 |      11.42 |   166.65 |          329.76 |  5.41 |
| ViT-S    | R1       |        5 | 0.01 | 0.0005 |       69.03 |    55.9  |         73.83 |  9.52 |      11.06 |   157.93 |          329.7  |  5.65 |
| ViT-S    | R1       |       20 | 0.1  | 0.0005 |       69.13 |    51.04 |         69.95 |  5.52 |       6.57 |    17.61 |           61.8  |  6.3  |
| ViT-S    | R1       |       60 | 0.1  | 0.0005 |       74.96 |    50.46 |         73    |  7.14 |       9.27 |    24.85 |           68.85 |  6.14 |
| ViT-S    | R1       |       60 | 0.1  | 0      |       57.75 |    40.68 |         58.18 |  5.15 |       5.74 |    39.61 |          160.15 | 13.27 |
| ViT-S    | R1       |        5 | 0.1  | 0.0005 |       47.25 |    40.63 |         53.52 |  2.01 |       2.06 |     6.24 |           27.15 |  4.7  |
| ViT-S    | R1       |       20 | 0.1  | 0      |       48.56 |    39.46 |         52.7  |  2.66 |       2.84 |    13.71 |           88.99 | 11.37 |
| ViT-S    | R1       |        5 | 0.1  | 0      |       39.02 |    35.31 |         46.66 |  1.82 |       1.9  |     6.97 |           50.86 |  6.5  |

## Selection accuracy, individual encoders: two versions of the same architecture, gap larger than seed noise

| Selector | S1 (dev) (695 of 1782 pairs) | S2 (random) (921 of 1782 pairs) | S3 (new type) (480 of 1749 pairs) | S2+S3 (test) (1401 of 3531 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 80.1% (52-100) | 87.8% (68-100) | 57.8% (21-98) | 77.6% (58-95) |
| Baseline: seen-class balanced accuracy | 84.0% (58-100) | 88.9% (71-99) | 61.0% (25-99) | 79.4% (60-95) |
| Participation ratio | 74.5% (48-93) | 83.9% (73-94) | 74.6% (48-97) | 80.7% (68-91) |
| Per-class participation ratio | 91.2% (78-100) | 92.6% (84-98) | 80.2% (58-99) | 88.4% (79-96) |
| RankMe | 95.8% (89-100) | 96.7% (93-99) | 91.7% (74-100) | 95.0% (89-99) |
| Numerical rank | 76.1% (60-91) | 87.4% (76-96) | 83.5% (66-97) | 86.1% (77-94) |
| Per-class numerical rank | 87.8% (75-97) | 95.7% (91-99) | 84.9% (61-99) | 92.0% (84-97) |
| NC1 (lower) | 68.1% (41-92) | 82.2% (63-95) | 44.6% (18-79) | 69.3% (52-85) |
| Ceiling (truth from the other seeds) | 98.6% | 97.9% | 97.5% | 97.8% |

## Selection accuracy, individual encoders, ResNet18 only

| Selector | S1 (dev) (356 of 594 pairs) | S2 (random) (325 of 594 pairs) | S3 (new type) (218 of 594 pairs) | S2+S3 (test) (543 of 1188 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 61.5% (27-99) | 70.2% (27-99) | 7.1% (0-47) | 44.8% (17-76) |
| Baseline: seen-class balanced accuracy | 68.8% (35-100) | 73.8% (33-100) | 14.2% (2-61) | 49.9% (24-80) |
| Participation ratio | 57.0% (27-90) | 77.5% (57-94) | 45.9% (14-76) | 64.8% (45-81) |
| Per-class participation ratio | 84.0% (64-100) | 85.5% (69-98) | 57.8% (21-96) | 74.4% (57-92) |
| RankMe | 93.8% (80-100) | 95.4% (90-99) | 83.5% (44-100) | 90.6% (78-99) |
| Numerical rank | 58.8% (48-81) | 72.5% (57-88) | 72.0% (47-96) | 72.3% (57-85) |
| Per-class numerical rank | 83.4% (61-98) | 96.0% (83-100) | 76.4% (20-100) | 88.1% (69-99) |
| NC1 (lower) | 51.7% (15-92) | 65.2% (21-98) | 9.6% (0-84) | 42.9% (14-76) |
| Ceiling (truth from the other seeds) | 99.2% | 99.1% | 99.5% | 99.3% |

## Selection accuracy, individual encoders, VGG16 only

| Selector | S1 (dev) (87 of 594 pairs) | S2 (random) (381 of 594 pairs) | S3 (new type) (68 of 594 pairs) | S2+S3 (test) (449 of 1188 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 100.0% (100-100) | 96.1% (83-100) | 100.0% (100-100) | 96.7% (87-100) |
| Baseline: seen-class balanced accuracy | 100.0% (100-100) | 95.5% (84-100) | 100.0% (100-100) | 96.2% (87-100) |
| Participation ratio | 77.0% (49-100) | 80.6% (62-96) | 98.5% (94-100) | 83.3% (67-96) |
| Per-class participation ratio | 100.0% (100-100) | 95.0% (84-100) | 100.0% (100-100) | 95.8% (87-100) |
| RankMe | 100.0% (100-100) | 96.6% (90-100) | 100.0% (100-100) | 97.1% (92-100) |
| Numerical rank | 100.0% (100-100) | 95.7% (88-100) | 100.0% (100-100) | 96.3% (90-100) |
| Per-class numerical rank | 100.0% (100-100) | 95.7% (88-100) | 100.0% (100-100) | 96.3% (90-100) |
| NC1 (lower) | 100.0% (100-100) | 90.3% (74-98) | 98.5% (94-100) | 91.5% (79-98) |
| Ceiling (truth from the other seeds) | 94.3% | 99.0% | 94.1% | 98.2% |

## Selection accuracy, individual encoders, ViT-S only

| Selector | S1 (dev) (252 of 594 pairs) | S2 (random) (215 of 594 pairs) | S3 (new type) (194 of 561 pairs) | S2+S3 (test) (409 of 1155 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 99.6% (98-100) | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) |
| Baseline: seen-class balanced accuracy | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) | 100.0% (100-100) |
| Participation ratio | 98.4% (95-100) | 99.5% (98-100) | 98.5% (94-100) | 99.0% (96-100) |
| Per-class participation ratio | 98.4% (95-100) | 99.1% (97-100) | 98.5% (94-100) | 98.8% (96-100) |
| RankMe | 97.2% (92-100) | 99.1% (95-100) | 97.9% (93-100) | 98.5% (95-100) |
| Numerical rank | 92.3% (81-100) | 95.3% (80-100) | 90.7% (72-100) | 93.2% (82-99) |
| Per-class numerical rank | 89.7% (71-100) | 95.3% (80-100) | 89.2% (68-100) | 92.4% (80-99) |
| NC1 (lower) | 80.2% (57-100) | 93.5% (80-100) | 64.9% (42-90) | 80.0% (65-96) |
| Ceiling (truth from the other seeds) | 99.2% | 94.4% | 96.4% | 95.4% |

## Selection accuracy, individual encoders: one version of each architecture (different architectures)

| Selector | S1 (dev) (1245 of 3888 pairs) | S2 (random) (2462 of 3888 pairs) | S3 (new type) (1009 of 3816 pairs) | S2+S3 (test) (3471 of 7704 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 99.9% (100-100) | 98.5% (96-100) | 80.9% (52-97) | 93.4% (87-98) |
| Baseline: seen-class balanced accuracy | 99.9% (100-100) | 97.4% (94-100) | 83.4% (59-98) | 93.4% (87-98) |
| Participation ratio | 75.7% (56-88) | 76.6% (63-88) | 93.7% (82-99) | 81.6% (71-90) |
| Per-class participation ratio | 92.0% (78-98) | 69.9% (54-84) | 98.1% (92-100) | 78.1% (66-89) |
| RankMe | 99.0% (97-100) | 93.6% (86-98) | 98.6% (95-100) | 95.0% (90-98) |
| Numerical rank | 97.8% (94-100) | 93.6% (85-99) | 89.9% (72-99) | 92.6% (84-98) |
| Per-class numerical rank | 98.8% (96-100) | 97.6% (94-100) | 90.8% (74-100) | 95.6% (91-99) |
| NC1 (lower) | 98.2% (94-100) | 94.3% (88-98) | 81.1% (58-95) | 90.5% (84-95) |
| Ceiling (truth from the other seeds) | 98.6% | 99.6% | 97.8% | 99.1% |

## Selection accuracy, settings averaged over 3 seeds: two versions of the same architecture

| Selector | S1 (dev) (150 of 198 pairs) | S2 (random) (158 of 198 pairs) | S3 (new type) (130 of 198 pairs) | S2+S3 (test) (288 of 396 pairs) |
|---|---|---|---|---|
| Baseline: seen-class test accuracy | 84.0% | 83.5% | 57.7% | 71.9% |
| Baseline: seen-class balanced accuracy | 87.3% | 82.3% | 60.0% | 72.2% |
| Participation ratio | 76.0% | 81.6% | 73.1% | 77.8% |
| Per-class participation ratio | 91.3% | 90.5% | 78.5% | 85.1% |
| RankMe | 95.3% | 92.4% | 86.9% | 89.9% |
| Numerical rank | 80.0% | 83.2% | 81.2% | 82.3% |
| Per-class numerical rank | 88.7% | 90.2% | 82.3% | 86.6% |
| NC1 (lower) | 78.0% | 77.8% | 54.6% | 67.4% |

## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting

| Selector | only epochs (197 pairs) | only learning rate (173 pairs) | only weight decay (53 pairs) |
|---|---|---|---|
| Baseline: seen-class test accuracy | 79.2% | 80.3% | 44.3% |
| Baseline: seen-class balanced accuracy | 79.2% | 87.3% | 47.2% |
| Participation ratio | 75.6% | 75.1% | 100.0% |
| Per-class participation ratio | 78.2% | 95.4% | 90.6% |
| RankMe | 88.8% | 100.0% | 96.2% |
| Numerical rank | 86.8% | 91.0% | 62.3% |
| Per-class numerical rank | 89.8% | 99.1% | 79.2% |
| NC1 (lower) | 74.6% | 61.8% | 39.6% |

## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)

| Selector | S1 ResNet18 | S1 VGG16 | S1 ViT-S | S2 ResNet18 | S2 VGG16 | S2 ViT-S | S3 ResNet18 | S3 VGG16 | S3 ViT-S |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: seen-class test accuracy | 9.72 | 7.02 | 0.57 | 8.55 | 5.27 | 0.00 | 11.76 | 8.71 | 2.99 |
| Baseline: seen-class balanced accuracy | 9.72 | 0.02 | 0.57 | 8.55 | 5.27 | 2.65 | 11.76 | 1.60 | 3.71 |
| Participation ratio | 0.53 | 0.02 | 0.00 | 2.67 | 0.14 | 2.65 | 0.78 | 0.02 | 3.71 |
| Per-class participation ratio | 0.53 | 0.02 | 0.00 | 2.67 | 0.14 | 2.65 | 0.78 | 0.02 | 3.71 |
| RankMe | 0.53 | 0.02 | 0.00 | 2.67 | 0.00 | 2.65 | 0.78 | 0.02 | 3.71 |
| Numerical rank | 0.00 | 0.00 | 0.54 | 0.00 | 0.00 | 3.13 | 1.71 | 0.84 | 0.00 |
| Per-class numerical rank | 0.53 | 0.00 | 0.54 | 1.93 | 1.02 | 3.13 | 0.78 | 0.84 | 3.71 |
| NC1 | 9.72 | 7.02 | 0.57 | 8.55 | 5.27 | 2.65 | 11.76 | 8.71 | 3.71 |
| Random pick (expected) | 3.22 | 10.13 | 8.45 | 4.78 | 8.18 | 10.60 | 3.45 | 6.06 | 9.50 |

## Spearman correlation with unseen-class accuracy (seed-averaged settings)

| Selector | S1 ResNet18 | S1 VGG16 | S1 ViT-S | S2 ResNet18 | S2 VGG16 | S2 ViT-S | S3 ResNet18 | S3 VGG16 | S3 ViT-S |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: seen-class test accuracy | +0.19 | +0.87 | +0.92 | +0.43 | +0.91 | +0.95 | -0.56 | +0.51 | +0.71 |
| Baseline: seen-class balanced accuracy | +0.34 | +0.91 | +0.92 | +0.48 | +0.90 | +0.92 | -0.38 | +0.52 | +0.64 |
| Participation ratio | +0.24 | +0.36 | +0.95 | +0.62 | +0.73 | +0.94 | -0.04 | +0.54 | +0.78 |
| Per-class participation ratio | +0.75 | +0.86 | +0.95 | +0.69 | +0.90 | +0.97 | +0.22 | +0.61 | +0.80 |
| RankMe | +0.85 | +0.97 | +0.96 | +0.86 | +0.85 | +0.91 | +0.47 | +0.85 | +0.76 |
| Numerical rank | +0.37 | +0.96 | +0.84 | +0.78 | +0.81 | +0.83 | +0.41 | +0.80 | +0.77 |
| Per-class numerical rank | +0.71 | +0.96 | +0.86 | +0.90 | +0.85 | +0.83 | +0.34 | +0.84 | +0.66 |
| NC1 | -0.10 | -0.86 | -0.83 | -0.32 | -0.81 | -0.94 | +0.36 | -0.45 | -0.45 |
