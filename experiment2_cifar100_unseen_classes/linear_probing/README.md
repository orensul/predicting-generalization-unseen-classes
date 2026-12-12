# Linear probing on the unseen classes, and markers on the seen classes

| File | What it does |
|---|---|
| `eval_run.py` | For every run in `../runs/` that has `features.npz` and no result yet: trains the probes on the unseen classes, computes the markers on the seen classes, and writes `../results/<run>.json`. |

```bash
python eval_run.py                 # all runs, on the visible GPU
python eval_run.py --shard 3 8     # every 8th run starting at the 4th, to run 8 copies in parallel
python eval_run.py --runs_dir ../runs_grid --out_dir ../results_grid     # the grid runs
```

## Ground truth: probes on the 50 unseen classes

A linear classifier on frozen, standardised features: Adam, learning rate 1e-3, cosine schedule,
50 epochs, batch 512. Trained on the unseen-class train images, scored on the unseen-class test images.

| Key | Meaning |
|---|---|
| `probe50` | 50-way probe, 3 seeds. The main ground truth. |
| `probe10` | mean of five 10-way probes on fixed disjoint groups of the unseen classes, 3 seeds |
| `knn50` | cosine k-nearest-neighbour accuracy, k = 20 |

## Markers on the seen classes

Computed on seen-class test features (`markers_test`) and seen-class train features (`markers_train`),
in float64 on the GPU, with the definitions of `../../methods/markers.py`.

| Key | Meaning |
|---|---|
| `PR`, `PR_class` | participation ratio, global and per-class average |
| `RankMe` | RankMe |
| `NumRank`, `NumRank_class` | numerical rank (0.1% threshold), global and per-class average |
| `NC1` | neural collapse |
| `PR_over_d`, `RankMe_over_d`, `PR_proj512`, `RankMe_proj512`, `PR_class_proj512` | width controls: divided by the feature width, or computed after a fixed random projection of every encoder to 512 dimensions |
