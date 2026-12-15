"""Controls for experiment 3: how well do the untrained networks and raw pixels do on the unseen classes?

  python controls.py          (needs a GPU and the crops; prints a table and writes ../results/controls.csv)
Same probes as linear_probing/eval_run.py. Untrained: 3 random initialisations per architecture. EXP3_DATASET=nuscenes uses the nuScenes crops.
"""
import os, sys
import numpy as np, pandas as pd, torch
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "training")); sys.path.insert(0, os.path.join(EXP, "linear_probing"))
import nuim_common as C, train as T, eval_run as E  # noqa: E402
dev = torch.device("cuda")


def scores(Xtr, ytr, Xte, yte):
    r = {f"shot{k}": float(np.mean(E.few_shot(Xtr, ytr, Xte, yte, k))) for k in E.SHOTS}
    r["full"] = float(np.mean([E.linear_probe(Xtr, ytr, Xte, yte, s)[0] for s in range(3)]))
    return r


if __name__ == "__main__":
    X = np.load(os.path.join(C.CROPS, "X.npy"), mmap_mode="r"); rows = []
    for sp in C.SPLITS:
        parts = C.split_indices(sp)
        xtr, ytr = C.load_part(X, *parts["unseen_train"], dev); xte, yte = C.load_part(X, *parts["unseen_test"], dev)
        rows.append(dict(split=sp, control="raw pixels", seed=0, **scores(C.normalize(xtr).flatten(1), ytr, C.normalize(xte).flatten(1), yte)))
        for arch in C.ARCHS:
            for seed in range(3):
                torch.manual_seed(seed); T.MF = C.memory_format(arch); net = C.make_model(arch, 18).to(dev).to(memory_format=T.MF)
                ftr, _ = T.forward_all(net, xtr); fte, _ = T.forward_all(net, xte)
                rows.append(dict(split=sp, control=f"untrained {arch}", seed=seed, **scores(torch.tensor(ftr, device=dev), ytr, torch.tensor(fte, device=dev), yte)))
    d = pd.DataFrame(rows); os.makedirs(C.RESULTS, exist_ok=True); d.to_csv(os.path.join(C.RESULTS, "controls.csv"), index=False)
    print(d.groupby(["split", "control"])[[f"shot{k}" for k in E.SHOTS] + ["full"]].mean().round(1).to_string())
