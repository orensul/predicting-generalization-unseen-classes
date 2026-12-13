# Experiment 1: pretrained ImageNet models (V1 vs V2 weights)

Reproduction of the pretrained-weight selection experiment of Chou et al. (ICLR 2026, Section 4, their
"Experiment 2"), with RankMe and NC1 added.

**Question.** torchvision ships two sets of ImageNet weights for many architectures. V2 always has the
higher ImageNet accuracy. For a new dataset, which version gives the better frozen features, and can a
marker computed on ImageNet alone tell?

**Design.**
- 25 architectures x 2 weight versions = 50 encoders (`models/`). No training.
- Ground truth: linear probe on frozen penultimate features of 7 datasets (`linear_probing/`).
- Markers: computed on the 50,000 ImageNet validation images (`markers/`).
- Score: over the 175 (architecture, dataset) pairs, how often the version with the larger marker is
  the one with the higher probe accuracy (`analysis/`).

**Results** (paper-style probe, markers on all 50,000 images):

| Selector | Selection accuracy | V2 larger in |
|---|---|---|
| Per-class participation ratio | **66.3%** | 2 / 25 architectures |
| Per-class numerical rank (10% threshold) | 62.3% | 1 / 25 |
| Participation ratio, global | 49.1% | 18 / 25 |
| Numerical rank, global (10% threshold) | 43.4% | 22 / 25 |
| NC1 | 40.6% (59.4% with the opposite sign) | 21 / 25 |
| RankMe | 37.1% | 23 / 25 |
| Baseline: ImageNet top-1 accuracy (always picks V2) | 40.6% | 25 / 25 |
| Trivial reference: always pick V1 | 59.4% | |

Left out because they give no result here: numerical rank at the 0.1% threshold (identical for V1 and
V2 in all 25 architectures, so it makes no choice; the 10% threshold is used instead) and GLUE (not
run).

- V2 transfers better in only 40.6% of pairs (the paper reports 37.2%), so choosing by ImageNet accuracy
  is worse than chance.
- Each marker makes one choice per architecture, which caps any marker at 73.1%.
- V2 wins on DTD (23 of 25 architectures) and Oxford Pets (16) and loses on the fine-grained datasets:
  Stanford Cars (3), Flowers-102 (5), FGVC Aircraft (7), HAM10000 (7), Food-101 (10).
- Markers computed over all classes together mostly prefer V2 and fail; markers computed inside each
  class mostly prefer V1 and do better.
- The probe recipe matters. The paper-style probe trains on raw features at learning rate 0.1, which
  underfits the V1 features because their norm is larger (27.1 against 12.1 on average). With the
  standard probe (standardised features) V2 is better in only 16.0% of pairs; per-class PR then scores
  90.9%, "always V1" 84.0%, and the ceiling is 91.4%. The ranking of the selectors is the same under
  both recipes.
- Differences from the paper: 7 of its 9 datasets (no iNaturalist, no Places365), 25 architectures
  instead of its 20 (its exact list is not published), and no GLUE.

## Steps

```bash
python linear_probing/download_data.py          # 7 downstream datasets -> ../data/pretrained/
python ../data/download_imagenet_val.py         # ImageNet validation (gated on Hugging Face)
bash linear_probing/run_all_probes.sh           # features + probes, 50 jobs over 8 GPUs -> results/<arch>__<V>.json
bash markers/run_all_markers.sh                 # PR, numerical rank, RankMe -> results/<arch>__<V>.imnet.json
bash markers/run_all_markers_extra.sh           # adds NC1 and looser rank thresholds -> results/<arch>__<V>.imnet2.json
python analysis/analyze_pretrained.py           # selection accuracy table
python analysis/sanity_accuracy.py              # is ImageNet accuracy a reliable selector?
```

The last two commands run on the result files stored in `results/` and need no GPU.

| Directory | Content |
|---|---|
| `models/` | which encoders are used and how they are loaded |
| `linear_probing/` | dataset loading, feature extraction, linear probes |
| `markers/` | markers on ImageNet validation features |
| `analysis/` | selection accuracy and sanity checks |
| `results/` | one JSON per encoder and the analysis outputs |
