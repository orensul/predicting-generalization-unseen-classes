"""Probes on the 5 unseen classes and markers on the seen classes, from cached features. One JSON per run in ../results/.

  python eval_run.py                # all runs with features.npz and no result yet, on the visible GPU
  python eval_run.py --shard 3 8    # every 8th run starting at 3 (for parallel use)
Ground truth (main): 5-way few-shot probe on the unseen classes. 5 crops per class are drawn from the unseen-class
crops of the train images (20 draws, the same for every encoder); a linear classifier on standardized features (Adam
1e-3, weight decay 1e-2, 200 full-batch steps) is scored on all unseen-class crops of the val images. The score is
balanced accuracy (mean recall over the 5 classes; chance 20%), averaged over the draws. The same probe is run for 1 to 200 crops per class
(SHOTS) to show how the result depends on the number of labelled examples; 5 is the main setting.
Secondary truth: the same probe trained on up to 1,000 crops per class (Adam 1e-3, cosine, 50 epochs, 3 seeds).
Markers: the functions of experiment 2 (../../experiment2_cifar100_unseen_classes/linear_probing/eval_run.py), on
seen-class crops of the val images: classes with at least 50 crops, at most 500 crops per class (seed 42).
"""
import argparse, glob, json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); ROOT = os.path.dirname(EXP)
sys.path.insert(0, os.path.join(EXP, "training"))
from nuim_common import RESULTS, RUNS  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("exp2_eval_run", os.path.join(ROOT, "experiment2_cifar100_unseen_classes", "linear_probing", "eval_run.py"))
sys.path.insert(0, os.path.join(ROOT, "experiment2_cifar100_unseen_classes", "training"))
E2 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(E2)  # marker definitions of experiment 2
dev = torch.device("cuda")
MIN_PER_CLASS, MAX_PER_CLASS = 50, 500


def balanced(pred, y):
    return 100 * float(np.mean([(pred[y == c] == c).float().mean().item() for c in y.unique().tolist()]))


def linear_probe(Xtr, ytr, Xte, yte, seed, epochs=50, lr=1e-3, bs=512):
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
        pred = clf(Xte).argmax(1)
    return balanced(pred, yte), 100 * (pred == yte).float().mean().item()


SHOTS, DRAWS = [1, 2, 5, 10, 20, 50, 100, 200], 20        # crops per unseen class given to the probe


def few_shot(Xtr, ytr, Xte, yte, shots):
    """Balanced accuracy of the few-shot probe for each of the DRAWS support sets."""
    y = ytr.cpu().numpy(); out = []
    for d in range(DRAWS):
        rng = np.random.default_rng(d)
        idx = torch.tensor(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:shots] for c in np.unique(y)]), device=dev)
        A, ya = Xtr[idx], ytr[idx]; torch.manual_seed(d)
        mu, sd = A.mean(0, keepdim=True), A.std(0, keepdim=True) + 1e-6
        A, B = (A - mu) / sd, (Xte - mu) / sd
        clf = torch.nn.Linear(A.shape[1], int(ytr.max()) + 1).to(dev)
        opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(200):
            loss = torch.nn.functional.cross_entropy(clf(A), ya); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            out.append(balanced(clf(B).argmax(1), yte))
    return out


def knn(Xtr, ytr, Xte, yte, k=20):
    a = torch.nn.functional.normalize(Xtr, dim=1); b = torch.nn.functional.normalize(Xte, dim=1)
    return balanced(torch.mode(ytr[(b @ a.T).topk(k, dim=1).indices], dim=1).values, yte)


def marker_subset(y):
    """Indices of the marker crops: the same for every encoder of a split."""
    rng = np.random.default_rng(42); idx = []
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        if len(i) >= MIN_PER_CLASS: idx.append(np.sort(rng.permutation(i)[:MAX_PER_CLASS]))
    return np.concatenate(idx)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    p.add_argument("--runs_dir", default=RUNS); p.add_argument("--out_dir", default=f"{RESULTS}/runs")
    p.add_argument("--only", default="", help="comma-separated run-name prefixes, e.g. S4_,S5_ (default: all runs)")
    a = p.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    fps = [fp for fp in sorted(glob.glob(f"{a.runs_dir}/*/features.npz")) if os.path.basename(os.path.dirname(fp)).startswith(tuple(a.only.split(",")))]
    for fp in fps[a.shard[0]::a.shard[1]]:
        name = os.path.basename(os.path.dirname(fp)); out = f"{a.out_dir}/{name}.json"
        if os.path.exists(out) and "shot1" in json.load(open(out)): continue
        f = np.load(fp); log = json.load(open(fp.replace("features.npz", "train_log.json"))); P = log["params"]
        split, arch, tag, seed = name.split("_")
        r = dict(name=name, split=split, arch=arch, tag=tag, seed=int(seed[1:]), recipe=P["recipe"], epochs=P["epochs"], lr=P["lr"],
                 wd=P["wd"], dim=int(f["seen_test"].shape[1]), wall_s=log["wall_s"],
                 **{k: log[k] for k in ["seen_test_acc", "seen_test_bal_acc", "seen_train_acc", "seen_train_bal_acc"]})
        T = lambda k: torch.tensor(f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k], device=dev)
        Xtr, ytr, Xte, yte = T("unseen_train"), T("unseen_train_y"), T("unseen_test"), T("unseen_test_y")
        pr = [linear_probe(Xtr, ytr, Xte, yte, s) for s in range(3)]
        r.update(probe_bal=[x[0] for x in pr], probe_acc=[x[1] for x in pr], knn_bal=knn(Xtr, ytr, Xte, yte))
        for k in SHOTS: r[f"shot{k}"] = few_shot(Xtr, ytr, Xte, yte, k)
        y = f["seen_test_y"]; i = marker_subset(y)
        r["n_marker_crops"] = int(len(i)); r["n_marker_classes"] = int(len(np.unique(y[i])))
        r["markers"] = E2.markers(f["seen_test"][i].astype(np.float64), y[i])
        json.dump(r, open(out, "w"), indent=1)
        print(name, f"unseen 5-shot {np.mean(r['shot5']):.2f} full {np.mean(r['probe_bal']):.2f} seen {r['seen_test_acc']:.2f} PR {r['markers']['PR']:.2f}", flush=True)


if __name__ == "__main__":
    main()
