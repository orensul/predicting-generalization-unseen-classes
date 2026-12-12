"""Probes on unseen classes + markers on seen classes, from cached features. One JSON per run in ../results/.

  python eval_run.py                # all runs with features.npz and no result yet, on the visible GPU
  python eval_run.py --shard 3 8    # every 8th run starting at 3 (for parallel use)
Markers follow the definitions in ../../methods/markers.py (fp64, computed on the GPU).
"""
import argparse, glob, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
from common import EXP  # noqa: E402
dev = torch.device("cuda")


# ---------- probes ----------
def linear_probe(Xtr, ytr, Xte, yte, seed, epochs=50, lr=1e-3, bs=512):
    """Standardized features, Adam lr 1e-3, cosine schedule, 50 epochs, batch 512."""
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    clf = torch.nn.Linear(Xtr.shape[1], int(ytr.max()) + 1).to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            loss = torch.nn.functional.cross_entropy(clf(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        return 100 * (clf(Xte).argmax(1) == yte).float().mean().item()


def knn(Xtr, ytr, Xte, yte, k=20):
    a = torch.nn.functional.normalize(Xtr, dim=1); b = torch.nn.functional.normalize(Xte, dim=1)
    votes = ytr[(b @ a.T).topk(k, dim=1).indices]
    return 100 * (torch.mode(votes, dim=1).values == yte).float().mean().item()


def probes(f):
    Xtr, Xte = torch.tensor(f["unseen_train"], device=dev), torch.tensor(f["unseen_test"], device=dev)
    ytr, yte = torch.tensor(f["unseen_train_y"], device=dev), torch.tensor(f["unseen_test_y"], device=dev)
    r = dict(probe50=[linear_probe(Xtr, ytr, Xte, yte, s) for s in range(3)], knn50=knn(Xtr, ytr, Xte, yte))
    groups = np.random.default_rng(0).permutation(50).reshape(5, 10)        # same 5 groups for every run
    p10 = []
    for s in range(3):
        accs = []
        for g in groups:
            remap = torch.full((50,), -1, device=dev); remap[torch.tensor(g, device=dev)] = torch.arange(10, device=dev)
            mtr, mte = remap[ytr] >= 0, remap[yte] >= 0
            accs.append(linear_probe(Xtr[mtr], remap[ytr][mtr], Xte[mte], remap[yte][mte], s))
        p10.append(float(np.mean(accs)))
    r["probe10"] = p10
    return r


# ---------- markers ----------
def svals(X):
    """Singular values of X (descending) from the eigenvalues of the smaller Gram matrix (fp64)."""
    G = X.T @ X if X.shape[0] >= X.shape[1] else X @ X.T
    return torch.linalg.eigvalsh(G).clamp_min(0).flip(0).sqrt()

def pr(X):
    ev = svals(X - X.mean(0, keepdim=True)) ** 2
    return (ev.sum() ** 2 / (ev ** 2).sum()).item()

def numrank(X, t=1e-3):
    sv = svals(X - X.mean(0, keepdim=True))
    return int((sv >= sv[0] * t).sum())

def rankme(X, eps=1e-7):
    sv = svals(X); p = sv / sv.sum() + eps
    return torch.exp(-(p * p.log()).sum()).item()

def nc1(X, y, rcond=1e-3):
    cls = y.unique(); C = len(cls); muG = X.mean(0)
    SW = torch.zeros(X.shape[1], X.shape[1], dtype=X.dtype, device=dev); SB = torch.zeros_like(SW)
    for c in cls:
        Xc = X[y == c]; mu = Xc.mean(0); Z = Xc - mu
        SW += Z.T @ Z; SB += torch.outer(mu - muG, mu - muG)
    SW /= len(X); SB /= C
    ev, V = torch.linalg.eigh(SB); keep = ev > rcond * ev.max()
    return (torch.trace(SW @ ((V[:, keep] / ev[keep]) @ V[:, keep].T)) / C).item()

def markers(X, y):
    X = torch.tensor(X, device=dev, dtype=torch.float64); y = torch.tensor(y, device=dev)
    d = X.shape[1]; cls = y.unique()
    m = dict(PR=pr(X), RankMe=rankme(X), NumRank=numrank(X), NC1=nc1(X, y),
             PR_class=float(np.mean([pr(X[y == c]) for c in cls])),
             NumRank_class=float(np.mean([numrank(X[y == c]) for c in cls])))
    # width controls: divide by feature width, and Gaussian random projection of every model to 512 dims
    g = torch.Generator(device="cpu").manual_seed(0)
    P = (torch.randn(d, 512, generator=g, dtype=torch.float64) / 512 ** 0.5).to(dev); Xp = X @ P
    m.update(PR_over_d=m["PR"] / d, RankMe_over_d=m["RankMe"] / d, PR_proj512=pr(Xp), RankMe_proj512=rankme(Xp),
             PR_class_proj512=float(np.mean([pr(Xp[y == c]) for c in cls])))
    return m


def main():
    p = argparse.ArgumentParser(); p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    p.add_argument("--runs_dir", default=f"{EXP}/runs"); p.add_argument("--out_dir", default=f"{EXP}/results")
    a = p.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    paths = sorted(glob.glob(f"{a.runs_dir}/*/features.npz"))[a.shard[0]::a.shard[1]]
    for fp in paths:
        name = os.path.basename(os.path.dirname(fp)); out = f"{a.out_dir}/{name}.json"
        if os.path.exists(out): continue
        f = np.load(fp); log = json.load(open(fp.replace("features.npz", "train_log.json")))
        split, arch, recipe, seed = name.split("_")
        r = dict(name=name, split=split, arch=arch, recipe=recipe, seed=int(seed[1:]), dim=int(f["seen_test"].shape[1]),
                 seen_test_acc=log["seen_test_acc"], seen_train_acc=log["seen_train_acc"])
        r.update(probes(f))
        r["markers_test"] = markers(f["seen_test"], f["seen_test_y"])
        r["markers_train"] = markers(f["seen_train"], f["seen_train_y"])
        json.dump(r, open(out, "w"), indent=1)
        print(name, f"probe50 {np.mean(r['probe50']):.2f} probe10 {np.mean(r['probe10']):.2f} knn {r['knn50']:.2f} "
              f"PR {r['markers_test']['PR']:.2f}", flush=True)


if __name__ == "__main__":
    main()
