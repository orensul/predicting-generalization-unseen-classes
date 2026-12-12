# Results of experiment 2

| Files | Written by | Content |
|---|---|---|
| `<split>_<arch>_<recipe>_s<seed>.json` (108) | `linear_probing/eval_run.py` | feature width, seen-class train and test accuracy, the three ground truths on the unseen classes (`probe50`, `probe10`, `knn50`) and the markers on seen-class test and train images |
| `all_runs_test.csv` | `analysis/analyze_pairs.py` | the same values as one table, one row per encoder |
| `summary_acc50_test.md` | `analysis/analyze_pairs.py` | all result tables: per-encoder table, selection accuracy per split and pair set, selection regret, Spearman correlations |

Run names: split (S1, S2, S3), architecture, recipe (R1 basic, R2 strong) and training seed.
