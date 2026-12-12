# Markers on ImageNet validation features

The markers are computed on the source data only: the 50,000 ImageNet-1k validation images, with the
same preprocessing and feature hook as the probes.

| File | What it does |
|---|---|
| `imagenet_markers.py` | Extracts the features of one encoder and computes participation ratio, numerical rank and RankMe, global and per class. Also measures ImageNet top-1 under this preprocessing. Writes `../results/<arch>__<version>.imnet.json`. |
| `imagenet_markers_extra.py` | Same features, all markers of the first script plus NC1 and numerical rank at a 10% threshold. Writes `../results/<arch>__<version>.imnet2.json` and caches the features (float16) in `../results/imnet_feats/`, which is not in git. |
| `run_all_markers.sh`, `run_all_markers_extra.sh` | Run the two scripts for all 50 encoders over 8 GPUs. |

## Sampling settings

Every marker is computed in three settings; the key suffix in the result files names the setting.

| Setting | Images | Used for |
|---|---|---|
| `full` | all 50 per class | main results |
| `sub10` | 10 per class (seed 42) | check that fewer images give the same answer |
| `pair` | 2 random classes x 50 images, mean over 100 draws | the sampling the paper uses for GLUE |

Marker keys: `pr`, `rankme`, `nr` (numerical rank, 0.1%), `nr1e2` (1%), `nr1e1` (10%), `nc1`, and
`*_avg` for the per-class average. Definitions are those of `../../methods/markers.py`, computed in
float64 on the GPU.
