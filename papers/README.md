# Papers and code for the markers

| Method | Paper | File here | Official code |
|---|---|---|---|
| GLUE (effective dimension, radius, utility) and the experimental design | Chou, Kirsanov, Yang, Chung. *Diagnosing Generalization Failures from Representational Geometry Markers.* ICLR 2026. [arXiv:2603.01879](https://arxiv.org/abs/2603.01879) | `Chou2026_GLUE_geometry_markers_ICLR.pdf` | [chung-neuroai-lab/ood-generalization-geometry](https://github.com/chung-neuroai-lab/ood-generalization-geometry) |
| RankMe | Garrido, Balestriero, Najman, LeCun. *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank.* ICML 2023. [arXiv:2210.02885](https://arxiv.org/abs/2210.02885) | `Garrido2023_RankMe_ICML.pdf` | none found |
| Neural collapse (NC1) | Harun, Gallardo, Kanan. *Controlling Neural Collapse Enhances Out-of-Distribution Detection and Transfer Learning.* ICML 2025. [arXiv:2502.10691](https://arxiv.org/abs/2502.10691) | `Harun2025_neural_collapse_OOD_ICML.pdf` | [yousuf907/NC-OOD](https://github.com/yousuf907/NC-OOD) |
| Participation ratio | no separate paper here; the formula used is Eq. 3 in App. B.3 of Chou et al., which cites no source for it | (in the Chou et al. PDF) | `analysis/geo.py` in the Chou et al. repository |

## Notes on the code

- **Chou et al. repository.** Provides the baseline markers (participation ratio, NC1, numerical rank,
  feature and logit statistics), the CIFAR model definitions used in experiment 2, and per-run result
  tables. It has no license file, so it is cloned by `../setup_external.sh` instead of being copied.
- **GLUE package.** The Chou et al. code imports a `glue` package that is not public; access is
  requested through a form linked in their README. `../methods/markers.py` contains a reimplementation
  from the paper's formulas; see `../methods/README.md` for what it does and does not reproduce.
- **RankMe, third-party implementations** used as references in `../methods/check_against_references.py`:
  [stable-pretraining](https://github.com/galilai-group/stable-pretraining) (`callbacks/rankme.py`, uses eps 1e-5),
  [ngc-learn](https://github.com/NACLab/ngc-learn) (`utils/analysis/effective_dim.py`).
  [reptrix](https://github.com/BARL-SSL/reptrix) has a function called RankMe that uses centred covariance
  eigenvalues, which is a different quantity.
- **NC-OOD repository.** Mostly a training method (entropy regularisation and a fixed ETF projector).
  Only its NC1 metric (`nc_eval/nc_criteria.py`) is relevant here.

The PDFs are the arXiv versions.
