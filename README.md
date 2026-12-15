# Predicting generalization to unseen classes

Given several trained vision encoders, can we tell which one will do better on classes it has never
seen, using only data from the classes it was trained on?

This repository tests label-free "geometry markers" computed on seen-class features against the
obvious baseline, accuracy on the seen classes. A marker is scored by **pairwise selection accuracy**:
for every pair of encoders, does the marker pick the one with the higher linear-probe accuracy on the
unseen classes? Chance is 50%.

## Markers

| Marker | What it measures | Source |
|---|---|---|
| Participation ratio (PR), global and per class | effective number of feature dimensions | [Chou et al., ICLR 2026](https://arxiv.org/abs/2603.01879), App. B.3 |
| RankMe | entropy-based effective rank | [Garrido et al., ICML 2023](https://arxiv.org/abs/2210.02885) |
| Neural collapse (NC1) | within-class spread relative to between-class spread | [Harun et al., ICML 2025](https://arxiv.org/abs/2502.10691); [Chou et al., ICLR 2026](https://arxiv.org/abs/2603.01879) |
| Numerical rank | singular values above 0.1% of the largest | [Chou et al., ICLR 2026](https://arxiv.org/abs/2603.01879) |
| GLUE (effective dimension, radius, utility) | geometry of class manifolds | [Chou et al., ICLR 2026](https://arxiv.org/abs/2603.01879); reimplemented, **not used in the two experiments** (see `methods/`) |

### Global and per-class participation ratio

Both use the same formula; they differ in which features it is applied to.

Participation ratio (PR) takes the eigenvalues λ of the feature covariance and computes
(Σλ)² / Σλ². It counts how many directions the features effectively spread over: if all variance
lies along one direction PR is 1, and if it is spread evenly over k directions PR is k.

| | Computed on | What it measures |
|---|---|---|
| Global PR | all features together, centred on the overall mean | how many dimensions the encoder uses to lay out the whole dataset; dominated by the differences between classes |
| Per-class PR | each class separately, centred on that class's own mean, then averaged over the classes | how many dimensions a single class still varies over; the differences between classes are removed |

A per-class value cannot exceed the number of images in the class minus one (49 for the 50 ImageNet
validation images per class).

## Experiment 1: pretrained ImageNet models

25 torchvision architectures, each with two weight versions (V1 and V2). Markers on the 50,000
ImageNet validation images. Ground truth: linear probes on 7 downstream datasets. 25 x 7 = 175
(architecture, dataset) pairs. No training.

**The 25 architectures** (torchvision names):

| Family | Models |
|---|---|
| ResNet | `resnet50`, `resnet101`, `resnet152` |
| ResNeXt | `resnext50_32x4d`, `resnext101_32x8d` |
| Wide ResNet | `wide_resnet50_2`, `wide_resnet101_2` |
| RegNetX | `regnet_x_400mf`, `regnet_x_800mf`, `regnet_x_1_6gf`, `regnet_x_3_2gf`, `regnet_x_8gf`, `regnet_x_16gf`, `regnet_x_32gf` |
| RegNetY | `regnet_y_400mf`, `regnet_y_800mf`, `regnet_y_1_6gf`, `regnet_y_3_2gf`, `regnet_y_8gf`, `regnet_y_16gf`, `regnet_y_32gf` |
| EfficientNet | `efficientnet_b1` |
| MobileNet | `mobilenet_v2`, `mobilenet_v3_large` |
| Vision Transformer | `vit_b_16` |

**V1 and V2** are two sets of ImageNet-1k weights for the same architecture; only the training recipe
differs.

| Version | Weights | Training |
|---|---|---|
| V1 | `IMAGENET1K_V1` | the original recipe |
| V2 | `IMAGENET1K_V2` | the newer torchvision recipe: longer training, stronger augmentation, label smoothing and other changes |

V2 has the higher ImageNet top-1 accuracy in all 25 architectures, by 0.3 to 4.7 points (2.8 on
average). One exception to the naming: `vit_b_16` has no `IMAGENET1K_V2`, so its V2 is
`IMAGENET1K_SWAG_E2E_V1`, which also differs in pretraining data and input size (384 pixels instead
of 224).

**The 7 downstream datasets:**

| Dataset | Content | Classes |
|---|---|---|
| Flowers-102 | flower species | 102 |
| Stanford Cars | car make, model and year | 196 |
| Oxford-IIIT Pets | cat and dog breeds | 37 |
| Food-101 | dishes | 101 |
| DTD | textures | 47 |
| FGVC-Aircraft | aircraft variants | 100 |
| HAM10000 | skin lesion types | 7 |

**How unseen are these datasets?** This is an assumption, not something we checked.
- The V1 and V2 weights are trained on the ImageNet-1k training set only, according to torchvision, so
  the images of the 7 datasets were not used in training. We did not search for duplicate images.
- The classes are only partly new. ImageNet-1k contains about 120 dog breeds and a few cat breeds, so
  much of Oxford-IIIT Pets is effectively seen. It also has some food, flower, car and aircraft
  categories, at a coarser level than the downstream labels. HAM10000 and DTD are the clearest cases
  of new classes.
- `vit_b_16` V2 (SWAG) was pretrained on a large set of Instagram images before ImageNet fine-tuning;
  what that set contained is not known to us.

Experiment 1 is therefore transfer to new datasets (a new domain and mostly finer or different
classes), not strictly unseen classes. Experiment 2 holds out classes by construction.

| Selector | Selection accuracy |
|---|---|
| Per-class participation ratio | **66.3%** |
| Per-class numerical rank (10% threshold) | 62.3% |
| Participation ratio, global | 49.1% |
| Numerical rank, global (10% threshold) | 43.4% |
| NC1 | 40.6% (59.4% with the opposite sign) |
| RankMe | 37.1% |
| Baseline: ImageNet top-1 accuracy (always picks V2) | 40.6% |
| Trivial reference: always pick V1 | 59.4% |

Left out because they give no result here: numerical rank at the 0.1% threshold of the Markers table
(identical for V1 and V2 in all 25 architectures, so it makes no choice; the 10% threshold is used
instead) and GLUE (not run).

**The source-accuracy baseline points the wrong way.** V2 has the higher ImageNet accuracy in every
architecture, so choosing by source accuracy means always picking V2. But V2 gives the better
downstream probe in only 40.6% of the 175 pairs; V1 wins the other 59.4%. The baseline is therefore
below the 50% of a coin flip.

**The best marker has a small real margin.** Per-class participation ratio is right in 66.3% of
pairs. Because V1 wins most pairs, the rule "always pick V1", which uses no information, already
scores 59.4%, so that is the fair comparison rather than 50%. Per-class PR is larger for V1 in 23 of
the 25 architectures, so it behaves almost like that rule, and its gain over it is about 7 points.

**Global and per-class PR disagree.** Global PR is larger for V2 in 18 of the 25 architectures and
scores 49.1%; per-class PR is larger for V2 in only 2 and scores 66.3%. V2 weights spread the class
centres over more dimensions but squeeze each class into fewer. A plausible reading, not tested here:
the stronger V2 recipe discards within-class variation that ImageNet labels do not need, and
fine-grained downstream tasks such as car models or aircraft variants rely on that variation, so the
encoder that keeps more of it (V1) transfers better.

## Experiment 2: our own encoders, seen and unseen CIFAR-100 classes

108 encoders trained from scratch on 50 CIFAR-100 classes (6 architectures x 2 training recipes x
3 seeds x 3 class splits). Markers on seen-class test images. Ground truth: 50-way linear probe on the
other 50 classes. 1,232 pairs on the two test splits.

| Selector | Selection accuracy |
|---|---|
| Participation ratio | 71.1% |
| Numerical rank | 70.5% |
| Per-class participation ratio | 67.1% |
| RankMe | 65.6% |
| NC1 (lower is better) | 60.5% |
| Baseline: seen-class test accuracy | **79.0%** |

Here the source-accuracy baseline is the best selector and no geometry marker beats it.

## Experiment 3: versions of one encoder, seen and unseen classes of nuImages and nuScenes

The same architecture trained from scratch with 24 settings (epochs x learning rate x weight decay x
recipe) on object crops of 18 of the 23 driving classes; 3 architectures (ResNet18, VGG16, ViT-S) x 3 seeds
x 3 class splits, 647 encoders on nuImages and 648 on nuScenes. Markers on seen-class crops of the val
images. Ground truth: 5-way linear probe on the 5 unseen classes with 5 labelled crops per class. Pairs are
two versions of the same architecture, on the two test splits.

| Selector | nuImages, ResNet18 | nuImages, all three | nuScenes, ResNet18 | nuScenes, all three |
|---|---|---|---|---|
| RankMe | **89.3%** | **94.7%** | 84.2% | 90.6% |
| Per-class numerical rank | 88.1% | 91.2% | **87.2%** | 89.1% |
| Per-class participation ratio | 79.5% | 89.5% | 84.6% | **91.4%** |
| Baseline: seen-class test accuracy | 58.3% | 83.3% | 53.6% | 77.2% |

For ResNet18 the rank markers select at 80-89% and seen-class accuracy is near chance. For VGG16 and ViT-S
seen-class accuracy selects almost perfectly (95-100%), because the grid contains failed trainings for
them. Details and limits: `experiment3_nuimages_unseen_classes/README.md`.

## Takeaway

- **Source accuracy can fail badly, but not always.** It is worse than chance in experiment 1 and the best
  selector in experiment 2.
- **No simple geometry marker is a reliable replacement yet.** Per-class participation ratio is the most
  promising, but in experiment 1 it is only about 7 points above "always pick V1". Global participation
  ratio and RankMe do not carry over between the two experiments, and NC1 has no stable direction.
- **A possible explanation, not confirmed.** In experiment 1 the two candidates share an architecture and
  differ in training recipe; in experiment 2 they mostly differ in architecture, and a better architecture
  tends to be better at everything. But our own stronger recipe in experiment 2 did not hurt transfer.
- **The ground truth depends on the probe recipe.** In experiment 1, a probe on standardised features
  changes how often V2 wins from 40.6% to 16.0%. The ranking of the selectors stays the same.
- **Practical reading.** To choose between different encoders, source accuracy is a reasonable first
  signal. The risky case is two versions of the same encoder; there, within-class geometry is the most
  promising cheap signal.

GLUE is not tested in either experiment because its official package is not public. The written
summary with all details is `docs/results_summary.tex`.

## Repository layout

| Directory | Content |
|---|---|
| `papers/` | the papers behind the markers and links to their code |
| `docs/` | presentation and written summary of the results |
| `methods/` | marker implementations and a check against reference implementations |
| `data/` | dataset download scripts (no data is stored in git) |
| `experiment1_pretrained_imagenet/` | models, linear probing, markers, analysis, results |
| `experiment2_cifar100_unseen_classes/` | training, linear probing, analysis, results |
| `experiment3_nuimages_unseen_classes/` | crop extraction, training, linear probing, analysis, results |
| `app/` | Streamlit app that shows the results of the three experiments |

Every directory has its own README.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # Python 3.12; the experiments were run on 8 x A100 40 GB
./setup_external.sh                    # clones the CIFAR model definitions used by experiment 2
```

The per-run results are in git, so the analysis scripts and the app run without a GPU:

```bash
python experiment1_pretrained_imagenet/analysis/analyze_pretrained.py
python experiment2_cifar100_unseen_classes/analysis/analyze_pairs.py
streamlit run app/streamlit_app.py
```

To reproduce from scratch, follow the README of each experiment.
