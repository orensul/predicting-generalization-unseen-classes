# Analysis

All scripts read the per-run JSON files and need no GPU.

| File | What it does |
|---|---|
| `analyze_pairs.py` | Main analysis. Builds every pair of encoders inside a split and reports, per marker: pairwise selection accuracy with a cluster bootstrap interval, for three pair sets (same architecture with different recipe, different architecture with the same recipe, all pairs); selection regret when picking 1 of 12 encoders; Spearman correlation with unseen-class accuracy. Writes `../results/all_runs_<src>.csv` and `../results/summary_<truth>_<src>.md`. |
| `robustness_checks.py` | Repeats the selection accuracy with other ground truths (10-way probes, kNN), with markers on train images, for pairs binned by their source-accuracy gap, and without VGG19. |
| `analyze_grid.py` | The same analysis for the grid runs of `training/launch_grid.py` (`../results_grid/`). Those runs have not been evaluated yet, so there are no results for it in this repository. |

Options of `analyze_pairs.py`: `--truth acc50|acc10|knn50` (ground truth, default `acc50`) and
`--src test|train` (which seen-class images the markers use, default `test`).

Conventions:
- For every marker, higher is predicted to be better. The exception is NC1, whose direction is fitted
  on split S1 and then frozen (the fit gives "lower is better").
- A pair is counted only if its ground-truth gap exceeds 2 standard errors of the probe seeds.
- The bootstrap resamples (architecture, recipe) candidates inside each split, because the three seeds
  of one candidate are near-replicates.
