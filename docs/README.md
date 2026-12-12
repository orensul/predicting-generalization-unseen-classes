# Documentation

| File | Content |
|---|---|
| `presentation_predicting_generalization_to_unseen_classes.pdf` | Slide deck (44 slides). States the problem, then walks through the methods: text-based model selection (LOVM, TC-ESR), numerical rank, participation ratio, RankMe, neural collapse and GLUE, and the two experiments of Chou et al. (ICLR 2026). |
| `results_summary.tex` | Written summary of the setup and results of the two experiments in this repository (LaTeX source; compile with `pdflatex results_summary.tex`, needs `pgfplots`). |

## Experiment names

Three numbering schemes appear in these documents:

| This repository | `results_summary.tex` | Chou et al. paper and the slide deck |
|---|---|---|
| Experiment 1, pretrained ImageNet models | Experiment A | their Experiment 2 (pretrained-weight selection), which it reproduces |
| Experiment 2, CIFAR-100 seen and unseen classes | Experiment B | not in the paper; a new design |

The paper's Experiment 1 (encoders trained on CIFAR-10, transfer to CIFAR-100) is described in the deck
but is not part of this repository.
