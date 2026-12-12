# Experiment 2: our own encoders, seen and unseen classes of CIFAR-100

**Question.** Train encoders on half of the CIFAR-100 classes. Which encoder gives the better frozen
features for the other half, and can a marker computed on the seen classes tell?

**Design.**
- 108 encoders trained from scratch: 6 architectures (ResNet18, ResNet50, VGG13, VGG19, MobileNet,
  DenseNet121) x 2 recipes x 3 seeds x 3 class splits (`training/`).
- Class splits: S1 and S2 are random 50 / 50 splits; S3 holds out 10 whole superclasses, so the unseen
  classes are further from the seen ones. S1 is the development split; results are reported on S2 + S3.
- Ground truth: 50-way linear probe on the 50 unseen classes, 3 probe seeds (`linear_probing/`).
- Markers: on the 5,000 seen-class test images.
- Score: pairwise selection accuracy inside each split; a pair counts if its probe gap exceeds
  2 standard errors of the probe seeds (98% of pairs) (`analysis/`).

**Results** (S2 + S3; brackets are 95% bootstrap intervals):

| Selector | Different architecture, same recipe (535 pairs) | All pairs (1,232) |
|---|---|---|
| Seen-class test accuracy | 82.8% (70-93) | 79.0% (69-87) |
| Participation ratio | 76.8% (58-93) | 71.1% (54-86) |
| Numerical rank | 72.3% (53-88) | 70.5% (56-83) |
| Per-class participation ratio | 63.7% (42-83) | 67.1% (49-83) |
| RankMe | 66.7% (45-84) | 65.6% (48-80) |
| NC1 (lower = better) | 60.7% (37-82) | 60.5% (44-77) |

- Source accuracy is the best selector; participation ratio is the best geometry marker.
- The intervals are wide and overlap: there are only 12 independent candidates per split.
- The stronger recipe raised source accuracy, unseen-class accuracy and participation ratio together,
  so it did not separate the selectors the way V1 / V2 weights do in experiment 1.
- When two different architectures are within 2 points of source accuracy (153 pairs), source accuracy
  is near chance (55.6%) and numerical rank, RankMe and per-class PR score 83-95%. This subset was
  chosen after seeing the results and is confounded with feature width; it is not a finding yet.
- Feature width: RankMe and numerical rank mostly track feature width across architectures.
  Participation ratio does not (75.1% after projecting every encoder to 512 dimensions, 76.8% before).
- One weak model: VGG19 is far worse than the rest on unseen classes (33-40%) and has the lowest
  participation ratio. Without it, participation ratio falls to 65.1% across architectures while source
  accuracy stays at 84.5%.
- The ordering is unchanged with 10-way probes or cosine kNN as ground truth, and on all three splits.
- The full tables, including S1, seed-averaged candidates, selection regret and Spearman correlations,
  are in `results/summary_acc50_test.md`.

## Steps

```bash
../setup_external.sh                          # CIFAR model definitions -> ../external/
python ../data/download_cifar100.py           # CIFAR-100 arrays -> ../data/
python training/launch.py                     # trains the 108 encoders on 8 GPUs -> runs/<name>/
python linear_probing/eval_run.py             # probes + markers -> results/<name>.json
python analysis/analyze_pairs.py              # all tables -> results/summary_acc50_test.md
python analysis/robustness_checks.py          # other ground truths, similar-accuracy pairs, no VGG19
```

`runs/` (checkpoints and cached features, about 28 GB) is not in git. `results/` is, so the two
analysis commands run without a GPU.

| Directory | Content |
|---|---|
| `training/` | class splits, models, training of the encoders, feature caching |
| `linear_probing/` | probes on the unseen classes and markers on the seen classes |
| `analysis/` | selection accuracy, regret, correlations, robustness checks |
| `results/` | one JSON per encoder and the summary tables |
