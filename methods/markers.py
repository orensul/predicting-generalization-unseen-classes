"""
Representational-geometry markers for predicting OOD generalization.

Reimplementation of the GLUE markers (D_eff, R_eff, Psi_eff) from
  Chou, Kirsanov, Yang, Chung, "Diagnosing Generalization Failures from
  Representational Geometry Markers", ICLR 2026 (arXiv:2603.01879), App. B.3.1
  Chou et al., "Feature Learning beyond the Lazy-Rich Dichotomy", ICML 2025
  (arXiv:2503.18114), Algorithm 2.
The official GLUE package is not public, so this follows the paper's formulas:

  For each sample k: t ~ N(0, I_N), y ~ Unif({-1,+1}^P)
    lambda* = argmin_{lambda >= 0} || t - sum_{mu,i} y_mu lambda_{mu,i} z_{mu,i} ||^2   (NNLS)
    anchor  s_mu(k) = sum_i lambda_{mu,i} z_{mu,i} / sum_i lambda_{mu,i}             (if active)
  s0_mu = E_k[ s_mu(k) ],  s1_mu(k) = s_mu(k) - s0_mu
  S_y = diag(y) S, S_{y,0} = diag(y) S_0, S_{y,1} = diag(y) S_1   (rows = active manifolds)
    a = (S_y t)^T (S_y S_y^T)^+ (S_y t)
    b = (S_{y,1} t)^T (S_{y,1} S_{y,1}^T)^+ (S_{y,1} t)
    c = (S_{y,1} t)^T (S_{y,0} S_{y,0}^T + S_{y,1} S_{y,1}^T)^+ (S_{y,1} t)
  D_eff = E[b]/P,  R_eff = sqrt(E[c]/E[b-c]),  Psi_eff = E[c]/E[a],  alpha = P/E[a]
  Identity: alpha = Psi_eff (1 + R_eff^-2) / D_eff.

Baselines follow the repo chung-neuroai-lab/ood-generalization-geometry (analysis/geo.py,
analysis/stat.py) plus RankMe (Garrido et al., ICML 2023).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


# ──────────────────────────────────────────────────────────────────────────────
# GLUE
# ──────────────────────────────────────────────────────────────────────────────

def _project_onto_cone(points_signed: np.ndarray, t: np.ndarray):
    """Nonnegative least squares: min_{lam>=0} ||t - A lam||, A = points_signed.T (N x K)."""
    lam, _ = nnls(points_signed.T, t, maxiter=50 * points_signed.shape[0])
    return lam


def glue_analysis(manifolds, n_samples: int = 200, seed: int = 0, dichotomy: str = "random",
                  return_details: bool = False):
    """
    manifolds: list of P arrays, each (M_mu, N) — points of one class manifold.
    n_samples: number of (t, y) samples used to estimate expectations.
    dichotomy: 'random' -> y ~ Unif({-1,+1}^P) per sample (Algorithm 2 of Chou et al. 2025).
               'one_vs_rest' -> y = +1 on one random manifold, -1 elsewhere.
    Returns dict with dimension (D_eff), radius (R_eff), utility (Psi_eff), capacity (alpha).
    """
    rng = np.random.default_rng(seed)
    P = len(manifolds)
    N = manifolds[0].shape[1]
    Z = np.concatenate(manifolds, axis=0).astype(np.float64)           # (K, N)
    owner = np.concatenate([np.full(len(m), mu) for mu, m in enumerate(manifolds)])

    anchors = np.full((n_samples, P, N), np.nan)
    active = np.zeros((n_samples, P), dtype=bool)
    ts = rng.standard_normal((n_samples, N))
    if dichotomy == "random":
        ys = rng.choice([-1.0, 1.0], size=(n_samples, P))
    elif dichotomy == "one_vs_rest":
        ys = -np.ones((n_samples, P))
        ys[np.arange(n_samples), rng.integers(0, P, n_samples)] = 1.0
    else:
        raise ValueError(dichotomy)

    proj_sq = np.zeros(n_samples)
    for k in range(n_samples):
        t, y = ts[k], ys[k]
        A = Z * y[owner][:, None]
        lam = _project_onto_cone(A, t)
        proj_sq[k] = float(np.sum((A.T @ lam) ** 2))
        for mu in range(P):
            w = lam[owner == mu]
            tot = w.sum()
            if tot > 0:
                anchors[k, mu] = (w @ Z[owner == mu]) / tot
                active[k, mu] = True

    # anchor centers: mean over samples where the manifold is active
    s0 = np.full((P, N), np.nan)
    for mu in range(P):
        if active[:, mu].any():
            s0[mu] = anchors[active[:, mu], mu].mean(axis=0)

    a_l, b_l, c_l = [], [], []
    for k in range(n_samples):
        idx = np.where(active[k])[0]
        if len(idx) == 0:
            a_l.append(0.0); b_l.append(0.0); c_l.append(0.0)
            continue
        t, y = ts[k], ys[k][idx]
        S = anchors[k, idx]
        S0 = s0[idx]
        S1 = S - S0
        Y = np.diag(y)
        Sy, Sy0, Sy1 = Y @ S, Y @ S0, Y @ S1
        u = Sy @ t
        v = Sy1 @ t
        a = u @ np.linalg.pinv(Sy @ Sy.T, hermitian=True) @ u
        b = v @ np.linalg.pinv(Sy1 @ Sy1.T, hermitian=True) @ v
        c = v @ np.linalg.pinv(Sy0 @ Sy0.T + Sy1 @ Sy1.T, hermitian=True) @ v
        a_l.append(a); b_l.append(b); c_l.append(c)
    a_arr, b_arr, c_arr = map(np.asarray, (a_l, b_l, c_l))

    Ea, Eb, Ec = a_arr.mean(), b_arr.mean(), c_arr.mean()
    D_eff = Eb / P
    R_eff = float(np.sqrt(Ec / max(Eb - Ec, 1e-12)))
    Psi_eff = Ec / Ea if Ea > 0 else np.nan
    alpha = P / Ea if Ea > 0 else np.nan

    out = {
        "dimension": float(D_eff),
        "radius": float(R_eff),
        "utility": float(Psi_eff),
        "capacity": float(alpha),
        "a": float(Ea / P), "b": float(Eb / P), "c": float(Ec / P),   # per-manifold E[a], E[b], E[c]
        "mean_active_manifolds": float(active.sum(1).mean()),
    }
    if return_details:
        out["details"] = dict(a=a_arr, b=b_arr, c=c_arr, proj_sq=proj_sq, active=active)
    return out


def subsample_manifolds(X: np.ndarray, labels: np.ndarray, n_points: int, rng) -> list[np.ndarray]:
    """Random subsample of n_points per class (without replacement). Returns list of (n_points, N)."""
    out = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        pick = rng.choice(idx, size=min(n_points, len(idx)), replace=False)
        out.append(X[pick])
    return out


def glue_repeated(X: np.ndarray, labels: np.ndarray, n_points: int = 50, n_repeats: int = 10,
                  n_samples: int = 200, seed: int = 0, dichotomy: str = "random"):
    """
    Paper protocol: repeatedly subsample n_points per class, run GLUE, report mean and SE.
    Returns dict {marker: (mean, se)} plus per-repeat values.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_repeats):
        mans = subsample_manifolds(X, labels, n_points, rng)
        rows.append(glue_analysis(mans, n_samples=n_samples, seed=seed * 1000 + r, dichotomy=dichotomy))
    keys = ["dimension", "radius", "utility", "capacity", "a", "b", "c", "mean_active_manifolds"]
    summary = {}
    for k in keys:
        vals = np.array([row[k] for row in rows], dtype=float)
        summary[k] = float(np.nanmean(vals))
        summary[k + "_se"] = float(np.nanstd(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    summary["per_repeat"] = rows
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Baselines (definitions match the paper repo)
# ──────────────────────────────────────────────────────────────────────────────

def participation_ratio(X: np.ndarray) -> float:
    """(sum lambda)^2 / sum lambda^2 over covariance eigenvalues of X (n_samples, N)."""
    Xc = X - X.mean(0, keepdims=True)
    ev = np.linalg.svd(Xc, compute_uv=False) ** 2
    return float(ev.sum() ** 2 / np.sum(ev ** 2))


def per_class_participation_ratio(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean([participation_ratio(X[labels == c]) for c in np.unique(labels)]))


def neural_collapse_1(X: np.ndarray, labels: np.ndarray, rcond: float = 1e-3) -> float:
    """NC1 = (1/C) tr(Sigma_W Sigma_B^+) with truncated pseudo-inverse of Sigma_B."""
    classes = np.unique(labels)
    C = len(classes)
    mu_G = X.mean(0)
    Sigma_W = np.zeros((X.shape[1], X.shape[1]))
    Sigma_B = np.zeros_like(Sigma_W)
    n_total = 0
    for c in classes:
        Xc = X[labels == c]
        mu_c = Xc.mean(0)
        Xcc = Xc - mu_c
        Sigma_W += Xcc.T @ Xcc
        n_total += len(Xc)
        d = mu_c - mu_G
        Sigma_B += np.outer(d, d)
    Sigma_W /= n_total
    Sigma_B /= C
    ev, V = np.linalg.eigh(Sigma_B)
    keep = ev > rcond * ev.max()
    if not keep.any():
        return 0.0
    pinv = (V[:, keep] / ev[keep]) @ V[:, keep].T
    return float(np.trace(Sigma_W @ pinv) / C)


def numerical_rank(X: np.ndarray, threshold_scale: float = 1e-3) -> int:
    Xc = X - X.mean(0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    return int(np.sum(sv >= sv[0] * threshold_scale))


def per_class_numerical_rank(X: np.ndarray, labels: np.ndarray, threshold_scale: float = 1e-3) -> float:
    return float(np.mean([numerical_rank(X[labels == c], threshold_scale) for c in np.unique(labels)]))


def rankme(X: np.ndarray, eps: float = 1e-7) -> float:
    """RankMe: exp(entropy of normalized singular values) of the (uncentered) embedding matrix."""
    sv = np.linalg.svd(X, compute_uv=False)
    p = sv / sv.sum() + eps
    return float(np.exp(-np.sum(p * np.log(p))))


def stat_markers(X: np.ndarray) -> dict:
    """Sparsity, mean pairwise distance/angle, mean |off-diagonal covariance|, numerical rank."""
    eps = 1e-6
    sparsity = float(np.mean(np.abs(X) > eps))
    cov = np.cov(X, rowvar=False)
    iu = np.triu_indices_from(cov, k=1)
    sq = np.sum(X ** 2, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    dist = np.sqrt(d2)
    normed = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
    cos = np.clip(normed @ normed.T, -1, 1)
    ang = np.arccos(cos)
    iu2 = np.triu_indices(len(X), k=1)
    return {
        "sparsity": sparsity,
        "mean_distance": float(dist[iu2].mean()),
        "mean_angle": float(ang[iu2].mean()),
        "mean_covariance": float(np.abs(cov[iu]).mean()),
        "numerical_rank": numerical_rank(X),
    }


def logit_markers(logits: np.ndarray, targets: np.ndarray) -> dict:
    z = logits - logits.max(1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    conf = probs.max(1)
    preds = probs.argmax(1)
    entropy = -(probs * np.log(probs + 1e-12)).sum(1)
    energy = -(np.log(np.exp(z).sum(1)) + logits.max(1))
    correct_logit = logits[np.arange(len(logits)), targets]
    masked = logits.copy()
    masked[np.arange(len(logits)), targets] = -np.inf
    margin = correct_logit - masked.max(1)
    return {
        "confidence": float(conf.mean()),
        "entropy": float(entropy.mean()),
        "energy_score": float(energy.mean()),
        "logit_margin": float(margin.mean()),
        "source_accuracy": float((preds == targets).mean()),
    }


def all_markers(X: np.ndarray, labels: np.ndarray, logits: np.ndarray | None = None,
                compute_glue: bool = False,
                glue_points: int = 50, glue_repeats: int = 10, glue_samples: int = 200,
                stat_subsample: int = 500, seed: int = 0) -> dict:
    """Compute the baseline markers on penultimate features X (n, N) with class labels.
    GLUE markers are optional (compute_glue=True) since the official package is not public."""
    rng = np.random.default_rng(seed)
    out = {}
    if compute_glue:
        g = glue_repeated(X, labels, n_points=glue_points, n_repeats=glue_repeats,
                          n_samples=glue_samples, seed=seed)
        for k in ["dimension", "radius", "utility", "capacity", "mean_active_manifolds"]:
            out[f"glue_{k}"] = g[k]
            out[f"glue_{k}_se"] = g[k + "_se"]
    out["participation_ratio"] = participation_ratio(X)
    out["per_class_participation_ratio"] = per_class_participation_ratio(X, labels)
    out["neural_collapse_1"] = neural_collapse_1(X, labels)
    out["per_class_numerical_rank"] = per_class_numerical_rank(X, labels)
    out["rankme"] = rankme(X)
    sub = np.concatenate([rng.choice(np.where(labels == c)[0], min(stat_subsample, np.sum(labels == c)),
                                     replace=False) for c in np.unique(labels)])
    out.update(stat_markers(X[sub]))
    if logits is not None:
        out.update(logit_markers(logits, labels))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Paper protocol (example.ipynb): class-sorted subsample, stat + PR + NC1, per-class averages
# ──────────────────────────────────────────────────────────────────────────────

def class_subsample(labels: np.ndarray, n_per_class: int, seed: int = 42) -> np.ndarray:
    """Indices of a class-sorted subsample with n_per_class per class (rng seeded as in the repo)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        out.append(idx[np.sort(rng.choice(len(idx), min(n_per_class, len(idx)), replace=False))])
    return np.concatenate(out)


def paper_feature_markers(X: np.ndarray, labels: np.ndarray, n_per_class: int = 500, seed: int = 42,
                          nc1: bool = True) -> dict:
    """All feature markers of the paper's table on one feature set:
    sparsity, mean distance/angle/covariance, numerical rank, PR, NC1, RankMe, and the per-class
    averages (*_avg) of sparsity/distance/angle/covariance/numerical rank/PR."""
    sub = class_subsample(labels, n_per_class, seed)
    Xs, ys = X[sub], labels[sub]
    out = stat_markers(Xs)
    out["participation_ratio"] = participation_ratio(Xs)
    out["rankme"] = rankme(Xs)
    if nc1:
        out["neural_collapse_1"] = neural_collapse_1(Xs, ys)
    per = [stat_markers(Xs[ys == c]) | {"participation_ratio": participation_ratio(Xs[ys == c])}
           for c in np.unique(ys)]
    for k in per[0]:
        out[f"{k}_avg"] = float(np.mean([p[k] for p in per]))
    return out


def paper_logit_markers(logits: np.ndarray, targets: np.ndarray) -> dict:
    """Logit markers incl. AUROC, ATC score and CE loss (analysis/logit.py)."""
    from sklearn.metrics import roc_auc_score
    out = logit_markers(logits, targets)
    z = logits - logits.max(1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    conf, preds = probs.max(1), probs.argmax(1)
    correct = preds == targets
    out["auroc"] = float(roc_auc_score(correct.astype(int), conf)) if 0 < correct.mean() < 1 else float("nan")
    sel = conf >= 0.95
    out["atc_score"] = float(correct[sel].mean()) if sel.any() else 0.0
    out["loss"] = float(-np.mean(np.log(probs[np.arange(len(targets)), targets] + 1e-12)))
    return out
