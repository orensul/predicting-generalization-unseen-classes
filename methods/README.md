# Marker implementations

| File | Content |
|---|---|
| `markers.py` | NumPy reference implementations of every marker. |
| `check_against_references.py` | Runs the participation ratio, RankMe and NC1 of `markers.py` and of independent implementations on the same feature matrices and prints the largest difference. |

## Markers in `markers.py`

`X` is the feature matrix: one row per image, one column per feature of the penultimate layer.

| Function | Definition |
|---|---|
| `participation_ratio(X)` | `(sum l)^2 / sum l^2` over the eigenvalues `l` of the covariance of `X` (centred). |
| `per_class_participation_ratio(X, y)` | the same on each class separately, averaged over classes. This is the participation ratio reported by Chou et al. |
| `rankme(X)` | singular values of `X` (not centred), normalised to sum to 1 plus 1e-7; exponential of their entropy. |
| `neural_collapse_1(X, y)` | `trace(S_W pinv(S_B)) / C`; between-class eigenvalues below 0.1% of the largest are dropped. |
| `numerical_rank(X)`, `per_class_numerical_rank(X, y)` | number of singular values of centred `X` that are at least 0.1% of the largest. |
| `stat_markers`, `logit_markers`, `paper_*` | the remaining feature and logit statistics of the Chou et al. tables (sparsity, distances, confidence, entropy, ...). Not used in the two experiments. |
| `glue_analysis`, `glue_repeated` | reimplementation of GLUE from the formulas in the paper. Not used in the two experiments; see below. |

The experiments compute the same quantities on the GPU in float64 (`experiment1_.../markers/`,
`experiment2_.../linear_probing/eval_run.py`); those copies follow these definitions.

## Check against reference implementations

```bash
python check_against_references.py "../experiment2_cifar100_unseen_classes/runs/S2_*_s0/features.npz"
```

Result on 12 encoders of experiment 2 (largest relative difference from `markers.py`):

| Comparison | Difference |
|---|---|
| Participation ratio vs the Chou et al. function | 1e-15 |
| Participation ratio vs `tr(C)^2 / tr(C^2)` | 1e-15 |
| RankMe vs ngc-learn | 0.16% |
| RankMe vs stable-pretraining | 15% as published (it uses eps 1e-5); 3e-15 with the same eps |
| NC1 vs NC-OOD | 3e-7 |

NC1 caveat: when the class means are nearly collapsed, the between-class covariance is close to
singular and the pseudo-inverse cutoff decides the value. On such models the NC-OOD code (SciPy's
default cutoff) and `markers.py` (0.1% cutoff) can differ by an order of magnitude or more.

## GLUE status

The official GLUE package is not public. The reimplementation here was compared with the per-run GLUE
values published in the Chou et al. repository, on 48 ResNet18 models retrained on their CIFAR-10 grid
(that comparison is not part of this repository):

| GLUE marker | Reproduced? |
|---|---|
| Effective dimension | at ranking level only (Spearman 0.99 across grid cells, values about 30% lower) |
| Effective radius, effective utility, capacity | no |

The published values have a capacity of about 0.038 for every model, including models whose features
have rank 4. A cone projection on those features cannot produce that, so the official package does
something the paper does not describe. Do not report the radius, utility or capacity of this
reimplementation as GLUE values.
