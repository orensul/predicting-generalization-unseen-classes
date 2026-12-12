"""
Effective-dimension markers on ImageNet-1k validation features (source/ID data) for one pretrained
backbone. Same preprocessing and feature hook as extract_probe.py (input to the last nn.Linear,
SxS bicubic resize, ImageNet normalization). NC1 is added by imagenet_markers_extra.py.

Markers: participation ratio (PR), per-class PR, numerical rank (NR, eps 1e-3, centred),
per-class NR, RankMe (uncentred, eps 1e-7). Three sampling settings:
  sub10 : 10 images/class x 1000 classes (rng seed 42)            -> global markers
  full  : all 50 images/class (50k)                                 -> global + per-class markers
  pair  : 2 random classes x 50 images, 100 repeats (seed 0), mean  -> the paper's GLUE sampling

Writes ../results/<arch>__<version>.imnet.json (separate from the probe file, which the probe
job rewrites; analyze_pretrained.py merges them).

  python imagenet_markers.py --arch resnet50 --version V1 --gpu 0
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE); REPO = os.path.dirname(EXP)
sys.path.insert(0, os.path.join(EXP, "linear_probing"))      # extract_probe.py, pt_data.py
sys.path.insert(0, os.path.join(REPO, "methods"))            # markers.py
from extract_probe import IMNET_MEAN, IMNET_STD, OUT, build, extract, last_linear  # noqa: E402
from pt_data import ImageList, ROOT as DATA  # noqa: E402
import markers as mk  # noqa: E402


def load_val():
    fs = sorted(glob.glob(os.path.join(DATA, "imagenet_val", "data", "validation-*.parquet")))
    d = pd.concat([pq.read_table(f, columns=["image", "label"]).to_pandas() for f in fs], ignore_index=True)
    return [im["bytes"] for im in d["image"]], d["label"].to_numpy().astype(np.int64)


# GPU (float64) versions of markers.py: participation_ratio, numerical_rank, rankme. Same definitions;
# one centred SVD serves PR and both NR thresholds (CPU numpy SVDs on 50k x 3712 thrashed 96 cores).
def gl(X):
    sc = torch.linalg.svdvals(X - X.mean(0, keepdim=True))
    su = torch.linalg.svdvals(X)
    ev = sc ** 2
    p = su / su.sum() + 1e-7
    # nr: paper threshold 1e-3 (saturates at min(n-1, dim) for pretrained features);
    # nr1e2: exploratory looser threshold 1e-2, NOT the paper's marker
    return {"pr": float(ev.sum() ** 2 / (ev ** 2).sum()), "nr": int((sc >= sc[0] * 1e-3).sum()),
            "nr1e2": int((sc >= sc[0] * 1e-2).sum()), "rankme": float(torch.exp(-(p * p.log()).sum()))}


def per(X, y):
    r = [gl(X[y == c]) for c in torch.unique(y)]
    return {"pr_avg": float(np.mean([d["pr"] for d in r])), "nr_avg": float(np.mean([d["nr"] for d in r])),
            "nr1e2_avg": float(np.mean([d["nr1e2"] for d in r]))}


def compute(X, y, device):
    out = {}
    s = mk.class_subsample(y, 10, seed=42)
    Xg, yg = torch.tensor(X, dtype=torch.float64, device=device), torch.tensor(y, device=device)
    out["sub10"] = gl(Xg[s])
    out["full"] = gl(Xg) | per(Xg, yg)
    rng = np.random.default_rng(0)
    classes = np.unique(y)
    reps = []
    for _ in range(100):
        cs = rng.choice(classes, 2, replace=False)
        idx = np.concatenate([rng.choice(np.where(y == c)[0], 50, replace=False) for c in cs])
        reps.append(gl(Xg[idx]) | per(Xg[idx], yg[idx]))
    out["pair"] = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True)
    p.add_argument("--version", choices=["V1", "V2"], required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=11)
    a = p.parse_args()
    out_path = os.path.join(OUT, f"{a.arch}__{a.version}.imnet.json")
    if os.path.exists(out_path):
        return
    device = torch.device(f"cuda:{a.gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model, w, size = build(a.arch, a.version, device)
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize(IMNET_MEAN, IMNET_STD)])
    src, y = load_val()
    # features + top-1 under OUR preprocessing (square bicubic resize, no centre crop)
    lin = last_linear(model)
    X = extract(model, ImageList(src, y, tf), device, a.workers).astype(np.float64)
    with torch.no_grad():
        logits = lin(torch.tensor(X, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
    res = {"arch": a.arch, "version": a.version}
    res["imagenet_markers"] = compute(X, y, device)
    res["imagenet_top1_ours"] = float(100 * (logits == y).mean())
    json.dump(res, open(out_path, "w"), indent=1)
    m = res["imagenet_markers"]
    print(f"{a.arch} {a.version}: top1 {res['imagenet_top1_ours']:.2f}  PR(full) {m['full']['pr']:.1f}  "
          f"NR(full) {m['full']['nr']}  RankMe(full) {m['full']['rankme']:.1f}", flush=True)


if __name__ == "__main__":
    main()
