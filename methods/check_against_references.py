"""
Check the baseline markers in markers.py against reference implementations, on the same feature matrices.

  python check_against_references.py "../experiment2_cifar100_unseen_classes/runs/S2_*_s0/features.npz"

Each file is an .npz with (seen_test, seen_test_y), as written by experiment 2's train_subset.py, or with (X, y).
The core lines of every reference are transcribed below (sources read on 2026-12-12):

  Participation ratio
    chou   chung-neuroai-lab/ood-generalization-geometry, analysis/geo.py: compute_participation_ratio (sklearn PCA)
    trace  tr(C)^2 / tr(C^2) on the covariance matrix C of the features
  RankMe
    ngc    NACLab/ngc-learn, utils/analysis/effective_dim.py: rankme (eps in the denominator)
    sp     galilai-group/stable-pretraining, callbacks/rankme.py (eps 1e-5 instead of the paper's 1e-7)
  NC1
    ncood  yousuf907/NC-OOD, nc_eval/nc_criteria.py: trace(Sw pinv(Sb)) / C in float32 with SciPy's default pinv
           cutoff. markers.neural_collapse_1 drops between-class eigenvalues below 1e-3 of the largest instead
           (Chou et al.); the two differ only when the class means are nearly collapsed.

Prints, per marker, the largest relative difference from markers.py over all files.
"""
import glob, os, sys
import numpy as np, torch, scipy.linalg as scilin
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import markers as mk


def pr_chou(X):
    ev = PCA().fit(X).explained_variance_
    return np.sum(ev) ** 2 / np.sum(ev ** 2)


def pr_trace(X):
    C = np.cov(X, rowvar=False)
    return np.trace(C) ** 2 / np.trace(C @ C)


def rankme_ngc(X, eps=1e-7):
    s = np.linalg.svd(X, compute_uv=False); tot = s.sum(); tot = tot if tot > 0 else 1.0
    p = s / (tot + eps); safe = np.where(p > 0, p, 1.0)
    return float(np.exp(-np.sum(p * np.log(safe))))


def rankme_sp(X):
    s = torch.linalg.svdvals(torch.from_numpy(X)); p = (s / torch.sum(s, axis=0)) + 1e-5
    return float(torch.exp(-torch.sum(p * torch.log(p))))


def nc1_ncood(X, y):
    h, t = torch.from_numpy(X).float(), torch.from_numpy(y); cls = torch.unique(t); C = len(cls)
    mean = [h[t == c].mean(0) for c in cls]; Sw = 0
    for c, m in zip(cls, mean):
        z = h[t == c] - m; Sw = Sw + z.T @ z
    Sw = Sw / len(h); M = torch.stack(mean).T; M_ = M - M.mean(1, keepdim=True); Sb = M_ @ M_.T / C
    return float(np.trace(Sw.numpy() @ scilin.pinv(Sb.numpy())) / C)


def main():
    files = sorted(glob.glob(sys.argv[1])) if len(sys.argv) > 1 else []
    if not files:
        print(__doc__); return
    worst = {}
    for f in files:
        z = np.load(f)
        X, y = (z["seen_test"], z["seen_test_y"]) if "seen_test" in z.files else (z["X"], z["y"])
        X = X.astype(np.float64)
        ours = dict(pr=mk.participation_ratio(X), rankme=mk.rankme(X), nc1=mk.neural_collapse_1(X, y))
        ref = {"PR vs chou": (ours["pr"], pr_chou(X)), "PR vs trace": (ours["pr"], pr_trace(X)),
               "RankMe vs ngc": (ours["rankme"], rankme_ngc(X)), "RankMe vs sp (eps 1e-5)": (ours["rankme"], rankme_sp(X)),
               "RankMe(eps 1e-5) vs sp": (mk.rankme(X, eps=1e-5), rankme_sp(X)), "NC1 vs ncood": (ours["nc1"], nc1_ncood(X, y))}
        for k, (a, b) in ref.items():
            worst[k] = max(worst.get(k, 0.0), abs(a - b) / abs(b))
        print(f"{os.path.basename(os.path.dirname(f)) or f}: PR {ours['pr']:.3f}  RankMe {ours['rankme']:.2f}  NC1 {ours['nc1']:.4f}", flush=True)
    print(f"\n{len(files)} feature matrices; largest relative difference from markers.py:")
    for k, v in worst.items():
        print(f"  {k:26s} {v:.2e}")


if __name__ == "__main__":
    main()
