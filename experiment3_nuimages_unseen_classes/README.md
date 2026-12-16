# Experiment 3: versions of one encoder, seen and unseen classes of nuImages and nuScenes

**Question.** Train the same architecture several times with different training settings, on 18 of the 23
object classes of a driving dataset. Which version gives the better frozen features for the 5 classes it
never saw, and can a marker computed on the seen classes tell?

**Design.**
- Data: object crops of [nuImages](https://www.nuscenes.org/nuimages) (the 2D-box companion of nuScenes, same
  23 object classes). Boxes with a short side of at least 40 pixels, resized to 64 x 64. Encoders are trained
  on crops of the official train images and everything is scored on the val images; the two share no drives.
- The whole experiment is repeated on [nuScenes](https://www.nuscenes.org/nuscenes) with the same classes,
  class splits, settings and code (see "The nuScenes repeat" below).
- 648 encoders per dataset, trained from scratch: 3 architectures x 24 settings x 3 seeds x 3 class splits
  (`training/`). Architectures: ResNet18, VGG16 and ViT-S, all unmodified and all trained with the same SGD
  grid. Settings: 5, 20 or 60 epochs x learning rate 0.1 or 0.01 x weight decay 5e-4 or 0 x recipe R1 (basic)
  or R2 (label smoothing + mixup / cutmix). One nuImages run (ViT-S, S3, R1, 60 epochs, learning rate 0.1, no
  weight decay, seed 0) diverged and is missing, so nuImages has 647 encoders.
- Class splits, 5 unseen classes each. S1 and S2 are random draws from the 15 classes that have enough crops
  for a probe; S3 holds out every class that is neither a vehicle nor a human. S1 is the development split;
  results are reported on S2 + S3.

  | Split | Unseen classes |
  |---|---|
  | S1 (random) | adult pedestrian, personal mobility, barrier, car, construction vehicle |
  | S2 (random) | construction worker, bicycle rack, car, motorcycle, truck |
  | S3 (new type) | barrier, debris, pushable / pullable object, traffic cone, bicycle rack |

- A seen-class crop is removed if an unseen-class object covers more than 5% of it, so the encoder does not
  see the unseen objects during training. This removes many crops when car or adult pedestrian is unseen.
- Ground truth: 5-way few-shot linear probe on the unseen classes. The probe gets k = 5 labelled crops per
  class (20 random draws, the same for every encoder) and is scored on the unseen-class crops of the val
  images: balanced accuracy, chance 20%. The same probe is also run for k = 1 to 200 (`linear_probing/`).
- Markers: the definitions of experiment 2, on seen-class crops of the val images.
- Score: pairwise selection accuracy inside each split, between two encoders of the same architecture with
  different settings. A pair counts only if its gap in unseen-class accuracy is larger than training-seed
  noise (`analysis/`). Pairs of different architectures are reported separately.

## Results

k = 5, test splits S2 + S3, pairs of versions of the same architecture. Brackets are 95% bootstrap intervals.

**nuImages** (647 encoders)

| Selector | ResNet18 (2,252 pairs) | VGG16 (1,405) | ViT-S (1,978) | All three (5,635) |
|---|---|---|---|---|
| RankMe | **89.3%** (82-95) | 99.0% | 97.9% | **94.7%** (91-97) |
| Per-class numerical rank | 88.1% (78-96) | 96.5% | 91.1% | 91.2% (86-95) |
| Per-class participation ratio | 79.5% (69-88) | 93.2% | 98.2% | 89.5% (84-94) |
| Numerical rank | 71.7% (62-80) | 95.8% | 91.7% | 84.7% (79-90) |
| Participation ratio | 71.9% (61-82) | 73.3% | 98.1% | 81.5% (73-89) |
| NC1 (lower = better) | 58.0% (41-74) | 95.6% | 82.7% | 76.1% (66-86) |
| Baseline: seen-class test accuracy | 58.3% (41-74) | 99.9% | 99.9% | 83.3% (72-93) |
| Ceiling (truth from the other seeds) | 98.7% | 97.5% | 96.8% | 97.7% |

**nuScenes** (648 encoders)

| Selector | ResNet18 (2,679 pairs) | VGG16 (1,815) | ViT-S (1,373) | All three (5,867) |
|---|---|---|---|---|
| RankMe | 84.2% (75-91) | 94.2% | 98.4% | 90.6% (85-95) |
| Per-class numerical rank | **87.2%** (79-93) | 91.9% | 89.1% | 89.1% (84-93) |
| Per-class participation ratio | 84.6% (78-91) | 95.9% | 98.8% | **91.4%** (86-95) |
| Numerical rank | 68.8% (60-77) | 91.2% | 89.0% | 80.4% (74-87) |
| Participation ratio | 72.8% (63-82) | 83.1% | 97.4% | 81.7% (74-89) |
| NC1 (lower = better) | 64.4% (50-78) | 87.9% | 64.7% | 71.7% (62-81) |
| Baseline: seen-class test accuracy | 53.6% (37-68) | 94.8% | 100.0% | 77.2% (66-88) |
| Ceiling (truth from the other seeds) | 99.0% | 97.0% | 94.9% | 97.4% |

- **The answer depends on the architecture.** For ResNet18 the rank markers (RankMe, per-class numerical rank,
  per-class participation ratio) select at 80-89% and seen-class accuracy is near chance (58% and 54%). For
  VGG16 and ViT-S seen-class accuracy selects almost perfectly (95-100%), and RankMe is close behind (94-99%).
- **Why the architectures differ.** Every ResNet18 setting trains properly (seen-class test accuracy 63-93% on
  nuImages, 52-86% on nuScenes), so the versions differ in how they fit, not whether they fit. Many VGG16 and ViT-S settings train
  badly under this SGD grid (seen-class test accuracy from 17% to 95% on nuImages), and the badly trained versions are also
  bad on the unseen classes: their worst settings score 30-42% at k = 5 on S2 and S3, each below raw pixels
  on the same split (38-43%). Telling a
  failed training from a successful one is easy for seen-class accuracy.
- **The ResNet18 result repeats on nuScenes.** On the new-type split S3, seen-class accuracy is far below
  chance on both datasets (20% on nuImages, 29% on nuScenes): the versions that fit the seen classes best are
  the worst on the unseen ones. Per-class numerical rank holds there at 90% and 82%, RankMe at 88% and 75%.
  On the random split S2, seen-class accuracy works for ResNet18 (81% and 80%), and RankMe is at 90% and 95%.
  The S3 result also holds with recipe R1 only (12 settings): seen-class accuracy 7% and 31%, RankMe 84% and 76%
  (`python analysis/analyze.py --recipe R1`, `summary_shot5_R1.md`).
- **RankMe and per-class numerical rank are the only selectors that are at least 84% in every column** of
  both tables. Pooled over the three
  architectures RankMe is ahead of seen-class accuracy (94.7% against 83.3% on nuImages, 90.6% against 77.2% on
  nuScenes), but the intervals overlap, and the pooled gap comes from ResNet18 on S3.
- **Picking one setting per split and architecture** (points of unseen-class accuracy lost against the best
  setting; S1, S2, S3):

  | | ResNet18 | VGG16 | ViT-S |
  |---|---|---|---|
  | nuImages, highest seen-class accuracy | 4.7, 4.3, 11.2 | 0.7, 2.7, 7.7 | 1.9, 0.0, 3.0 |
  | nuImages, highest RankMe | 1.0, 2.7, 0.8 | 0.0, 0.8, 0.0 | 1.4, 2.7, 3.7 |
  | nuImages, random pick (expected) | 4.1, 5.2, 4.4 | 10.7, 9.8, 7.2 | 11.8, 10.2, 9.6 |
  | nuScenes, highest seen-class accuracy | 6.7, 5.7, 12.6 | 4.3, 7.4, 7.2 | 1.7, 0.0, 5.8 |
  | nuScenes, highest RankMe | 0.0, 2.6, 4.1 | 0.0, 0.0, 3.6 | 5.9, 2.1, 6.6 |
  | nuScenes, random pick (expected) | 2.6, 4.6, 4.9 | 7.4, 10.2, 6.6 | 9.5, 9.2, 10.1 |

  For ResNet18 and VGG16 the setting with the highest RankMe loses less than the setting with the highest
  seen-class accuracy in all 12 cases, and for ResNet18 the latter is worse than a random pick in 5 of 6.
  For ViT-S neither is reliably better.
- **Pairs that differ in exactly one setting** (all architectures, S2 + S3): RankMe is at 80-100% for every
  setting on both datasets. Seen-class accuracy is at 71-89% for recipe, epochs and learning rate, and near
  chance when only the weight decay differs (57% and 55%, against 94% and 95% for RankMe).
- **Pairs of different architectures** (one version of each, S2 + S3): seen-class accuracy and RankMe are
  level on nuImages (95.7% and 95.5%); RankMe is slightly ahead on nuScenes (94.3% against 90.3%). The
  participation ratios are worse here (75-89%), so they do not compare across architectures.
- **Limits.**
  - Selection among VGG16 and ViT-S versions is easy because the grid contains failed trainings. No recipe was
    tuned per architecture; ViT-S in particular learns slowly with SGD at learning rate 0.1.
  - The intervals are bootstrap intervals over settings, 24 per split and architecture.
  - RankMe was not a good selector in experiment 1 (37%) or experiment 2 (66%), so its result here is about
    versions of one architecture on driving crops.
  - On nuScenes some unseen classes have few val crops (personal mobility 74, debris 83, bicycle rack 138).
- Full tables (S1, every architecture and split, seed-averaged settings, regret, Spearman):
  `results/summary_shot5.md` and `results_nuscenes/summary_shot5.md`; the same with the 1,000-crop probe as
  ground truth: `summary_full.md` in the same directories.

## How the result depends on k, the number of labelled crops per unseen class

All three architectures on nuImages (per architecture: `results/shots_selection_<arch>.png`; nuScenes:
`results_nuscenes/`):

![Selection accuracy against k](results/shots_selection.png)

ResNet18 on nuImages:

![Selection accuracy against k, ResNet18](results/shots_selection_ResNet18.png)

| Selector, S2 + S3 | k = 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| nuImages, all: RankMe | 87.7 | 90.7 | 94.7 | 94.9 | 95.0 | 93.7 | 93.0 | 92.9 |
| nuImages, all: seen-class test accuracy | 76.8 | 82.3 | 83.3 | 83.9 | 86.2 | 90.3 | 94.1 | 94.8 |
| nuImages, ResNet18: RankMe | 74.1 | 79.8 | 89.3 | 90.5 | 91.0 | 87.8 | 84.8 | 84.1 |
| nuImages, ResNet18: per-class numerical rank | 82.5 | 84.0 | 88.1 | 88.0 | 88.8 | 85.9 | 82.3 | 81.5 |
| nuImages, ResNet18: seen-class test accuracy | 47.5 | 55.6 | 58.3 | 62.6 | 69.2 | 78.0 | 85.6 | 87.0 |
| nuScenes, all: RankMe | 84.4 | 88.4 | 90.6 | 92.4 | 92.0 | 91.9 | 92.1 | 93.0 |
| nuScenes, all: seen-class test accuracy | 71.9 | 78.2 | 77.2 | 79.9 | 81.1 | 83.3 | 85.1 | 86.7 |
| nuScenes, ResNet18: RankMe | 72.9 | 80.5 | 84.2 | 88.0 | 87.9 | 87.0 | 85.9 | 86.6 |
| nuScenes, ResNet18: per-class numerical rank | 83.2 | 85.3 | 87.2 | 90.2 | 90.1 | 89.4 | 88.1 | 88.1 |
| nuScenes, ResNet18: seen-class test accuracy | 44.4 | 53.3 | 53.6 | 59.0 | 62.2 | 66.5 | 69.5 | 71.7 |

- With few labelled examples (k up to about 20) the rank markers are clearly better than seen-class accuracy
  for ResNet18 and in the pooled numbers. With many examples seen-class accuracy improves, because a probe
  with many examples rewards the encoders that were simply trained harder. On nuImages it catches up at
  k = 100; on nuScenes it stays behind at every k.
- On the new-type split S3, for ResNet18, the rank markers stay ahead at every k on both datasets (RankMe 66%
  to 99% on nuImages and 61% to 88% on nuScenes; seen-class accuracy 14% to 60% and 23% to 46%).
- For VGG16 and ViT-S seen-class accuracy is at 94-100% at every k.
- Numbers for every selector and split: `shots_selection.csv` and `shots_selection_<arch>.csv` in `results/`
  and `results_nuscenes/`.

![Unseen-class accuracy against k, ResNet18](results/shots_accuracy_ResNet18.png)

- At k = 5 the trained ResNet18 encoders are on average 10 to 17 points above an untrained ResNet18 on
  nuImages (7 to 13 on nuScenes). The gap between the best and worst ResNet18 setting is 10 to 13 points
  (7 to 14 on nuScenes), against a seed standard deviation of 0.9 to 1.6.
- VGG16 and ViT-S spread much more: 21 to 39 points between the best and worst setting, with a seed standard
  deviation of 2 to 6 points.
- Numbers: `shots_accuracy_<arch>.csv`, controls (untrained network, raw pixels) from `analysis/controls.py`.

## The nuScenes repeat

nuScenes labels objects with 3D boxes, so the crops are made differently (`data_prep/make_crops_nuscenes.py`):
- Each 3D box of a keyframe is projected into the six camera images; the 2D box is the rectangle around the
  projected corners, clipped to the image.
- A box is used if its visibility label is 60% or more, at least half of the rectangle is inside the image,
  and its short side is at least 40 pixels.
- The same object appears in up to 40 consecutive keyframes, so at most 10 crops per object are kept.
- Drives are split 80 / 20 at random into train and val, so no drive is on both sides.

Everything after the crops is the same code, selected with `EXP3_DATASET=nuscenes`; outputs go to
`runs_nuscenes/`, `results_nuscenes/` and `logs_nuscenes/`. Crop counts per class:
`results_nuscenes/class_counts.csv`.

## What changed from the first version of this experiment

The first version had 6 settings (3 training lengths x 2 recipes) of ResNet18 on nuImages and a probe trained
on 1,000 crops per unseen class. No selector was reliably above chance there, for reasons that lie in the setup:
- The test was too easy: with 1,000 crops per class an untrained ResNet18 already scores 65-78%, the trained
  versions 73-87%.
- In two of the three splits the differences between settings were as large as seed noise (the ceiling was
  75% in S1 and 67% in S3).
- There were only 15 pairs of settings per split, all along one axis.

The current version uses the few-shot probe, 24 settings, three architectures and two datasets, and counts a
pair only when its gap exceeds seed noise.

## Steps

```bash
../setup_external.sh                          # model definitions -> ../external/
# nuImages: metadata (v1.0-train, v1.0-val) and samples/ under ~/nuimages, or set NUIMAGES_ROOT
python data_prep/make_crops.py                # crops -> ../data/nuimages_crops/, counts -> results/class_counts.csv
python training/launch.py                     # trains the 648 encoders on 8 GPUs -> runs/<name>/
python linear_probing/eval_run.py             # probes + markers -> results/runs/<name>.json
python analysis/controls.py                   # untrained networks and raw pixels -> results/controls.csv
python analysis/analyze.py                    # all tables -> results/summary_shot5.md  (--truth full: 1,000-crop probe)
python analysis/plot_shots.py                 # the graphs against k, per architecture and pooled

# nuScenes: v1.0-trainval/ and samples/CAM_*/ under ~/nuscenes, or set NUSCENES_ROOT
python data_prep/make_crops_nuscenes.py       # crops -> ../data/nuscenes_crops/
export EXP3_DATASET=nuscenes                  # then the same five commands, from training/launch.py on
```

`runs/`, `runs_nuscenes/` (cached features) and the crops are not in git. `results/` and `results_nuscenes/`
are, so the analysis runs without a GPU.

| Directory | Content |
|---|---|
| `data_prep/` | object crops from the nuImages boxes and from the projected nuScenes boxes |
| `training/` | classes, class splits, settings, training of the encoders, feature caching |
| `linear_probing/` | few-shot probes on the unseen classes and markers on the seen classes |
| `analysis/` | selection accuracy, regret, correlations, controls, graphs against k |
| `results/`, `results_nuscenes/` | one JSON per encoder, class counts, controls, summary tables and graphs |
