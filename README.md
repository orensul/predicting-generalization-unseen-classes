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

## Experiment 1: pretrained ImageNet models

25 torchvision architectures, each with two weight versions (V1 and V2; V2 has higher ImageNet
accuracy in all 25). Markers on the 50,000 ImageNet validation images. Ground truth: linear probes on
7 downstream datasets. 175 (architecture, dataset) pairs. No training.

| Selector | Selection accuracy |
|---|---|
| Per-class participation ratio | **66.3%** |
| Always pick V1 (trivial reference) | 59.4% |
| NC1 | 40.6% (59.4% with the opposite sign) |
| ImageNet top-1 accuracy (always picks V2) | 40.6% |
| RankMe | 37.1% |
| Participation ratio, global | 49.1% |

Source accuracy is misleading here: the more accurate weights transfer worse in 59% of pairs. Per-class
PR is the best marker, but only 7 points above "always V1".

## Experiment 2: our own encoders, seen and unseen CIFAR-100 classes

108 encoders trained from scratch on 50 CIFAR-100 classes (6 architectures x 2 training recipes x
3 seeds x 3 class splits). Markers on seen-class test images. Ground truth: 50-way linear probe on the
other 50 classes. 1,232 pairs on the two test splits.

| Selector | Selection accuracy |
|---|---|
| Seen-class test accuracy | **79.0%** |
| Participation ratio | 71.1% |
| Numerical rank | 70.5% |
| Per-class participation ratio | 67.1% |
| RankMe | 65.6% |
| NC1 (lower is better) | 60.5% |

Here source accuracy is the best selector and no geometry marker beats it.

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
| `app/` | Streamlit app that shows the results of both experiments |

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
