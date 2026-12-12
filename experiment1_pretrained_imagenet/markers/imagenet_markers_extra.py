"""
All simple geometry baselines on ImageNet-1k validation features for one pretrained backbone, including the
two that imagenet_markers.py skipped: numerical rank at a 10% threshold and neural collapse (NC1).
Same preprocessing / feature hook as imagenet_markers.py. Definitions follow ../../methods/markers.py.

Markers per sampling setting (sub10, full, pair; see imagenet_markers.py):
  pr, rankme, nr (1e-3), nr1e2 (1e-2), nr1e1 (1e-1), nc1, and per-class averages pr_avg, nr_avg, nr1e2_avg, nr1e1_avg.
Writes ../results/<arch>__<version>.imnet2.json and caches features (fp16) in ../results/imnet_feats/ (not in git).

  python imagenet_markers_extra.py --arch resnet50 --version V1 --gpu 0
"""
import argparse, json, os, sys
import numpy as np, torch, torchvision.transforms as T
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE); REPO = os.path.dirname(EXP)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(EXP, "linear_probing")); sys.path.insert(0, os.path.join(REPO, "methods"))
from extract_probe import IMNET_MEAN, IMNET_STD, OUT, build, extract  # noqa: E402
from imagenet_markers import load_val  # noqa: E402
from pt_data import ImageList  # noqa: E402
import markers as mk  # noqa: E402


def svals(X):
    """Singular values (descending) from the eigenvalues of the smaller Gram matrix, fp64."""
    G = X.T @ X if X.shape[0] >= X.shape[1] else X @ X.T
    return torch.linalg.eigvalsh(G).clamp_min(0).flip(0).sqrt()


def gl(X):
    sc = svals(X - X.mean(0, keepdim=True)); su = svals(X); ev = sc ** 2; p = su / su.sum() + 1e-7
    r = {"pr": float(ev.sum() ** 2 / (ev ** 2).sum()), "rankme": float(torch.exp(-(p * p.log()).sum()))}
    for k, t in [("nr", 1e-3), ("nr1e2", 1e-2), ("nr1e1", 1e-1)]: r[k] = int((sc >= sc[0] * t).sum())
    return r


def nc1(X, y, rcond=1e-3):
    cls = torch.unique(y); C = len(cls); muG = X.mean(0)
    M = torch.stack([X[y == c].mean(0) for c in cls])                     # class means
    Z = X - M[torch.searchsorted(cls, y)]
    SW = Z.T @ Z / len(X); D = M - muG; SB = D.T @ D / C
    ev, V = torch.linalg.eigh(SB); keep = ev > rcond * ev.max()
    return float(torch.trace(SW @ ((V[:, keep] / ev[keep]) @ V[:, keep].T)) / C)


def per(X, y):
    r = [gl(X[y == c]) for c in torch.unique(y)]
    return {k + "_avg": float(np.mean([d[k] for d in r])) for k in ["pr", "nr", "nr1e2", "nr1e1"]}


def compute(X, y, device):
    Xg, yg = torch.tensor(X, dtype=torch.float64, device=device), torch.tensor(y, device=device)
    out = {}
    s = torch.tensor(mk.class_subsample(y, 10, seed=42), device=device)
    out["sub10"] = gl(Xg[s]) | {"nc1": nc1(Xg[s], yg[s])}
    out["full"] = gl(Xg) | per(Xg, yg) | {"nc1": nc1(Xg, yg)}
    rng = np.random.default_rng(0); classes = np.unique(y); reps = []
    for _ in range(100):                                                   # same draws as imagenet_markers.py
        cs = rng.choice(classes, 2, replace=False)
        idx = torch.tensor(np.concatenate([rng.choice(np.where(y == c)[0], 50, replace=False) for c in cs]), device=device)
        reps.append(gl(Xg[idx]) | per(Xg[idx], yg[idx]) | {"nc1": nc1(Xg[idx], yg[idx])})
    out["pair"] = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True); p.add_argument("--version", choices=["V1", "V2"], required=True)
    p.add_argument("--gpu", type=int, default=0); p.add_argument("--workers", type=int, default=11)
    a = p.parse_args()
    out_path = os.path.join(OUT, f"{a.arch}__{a.version}.imnet2.json")
    if os.path.exists(out_path): return
    device = torch.device(f"cuda:{a.gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    fdir = os.path.join(OUT, "imnet_feats"); os.makedirs(fdir, exist_ok=True); fp = os.path.join(fdir, f"{a.arch}__{a.version}.npy")
    src, y = load_val()
    model, w, size = build(a.arch, a.version, device)
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])
    X = extract(model, ImageList(src, y, tf), device, a.workers)
    np.save(fp, X.astype(np.float16)); np.save(os.path.join(fdir, "labels.npy"), y)
    del model; torch.cuda.empty_cache()
    res = {"arch": a.arch, "version": a.version, "imagenet_markers": compute(X.astype(np.float64), y, device)}
    json.dump(res, open(out_path, "w"), indent=1)
    m = res["imagenet_markers"]["full"]
    print(f"{a.arch} {a.version}: PR {m['pr']:.1f} NR1e1 {m['nr1e1']} RankMe {m['rankme']:.1f} NC1 {m['nc1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
