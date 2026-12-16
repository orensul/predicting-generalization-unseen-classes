"""Accuracy of every unseen class against k (labelled crops per class), from cached features. Runs on the CPU.

  python per_class.py [--arch ResNet18] [--workers 32]        (EXP3_DATASET=nuscenes: the nuScenes runs)
Same few-shot probe and the same 20 draws as eval_run.py; only the score is kept per class instead of averaged.
Writes ../results/shots_per_class_<arch>.csv: one row per split, configuration, seed, k and unseen class.
The mean over the 5 classes is compared with the stored balanced accuracy.
"""
import argparse, glob, json, os
from multiprocessing import get_context
import numpy as np, pandas as pd, torch
import eval_run as E
from nuim_common import RESULTS, RUNS, make_splits

E.dev = torch.device("cpu")
E.balanced = lambda pred, y: [100 * (pred[y == c] == c).float().mean().item() for c in range(5)]     # recall per class


def one(fp):
    torch.set_num_threads(1)
    name = os.path.basename(os.path.dirname(fp)); split, arch, tag, seed = name.split("_"); f = np.load(fp)
    T = lambda k: torch.tensor(f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k])
    d = [T(k) for k in ("unseen_train", "unseen_train_y", "unseen_test", "unseen_test_y")]
    stored = json.load(open(f"{RESULTS}/runs/{name}.json")); rows = []; gap = 0
    for k in E.SHOTS:
        r = np.mean(E.few_shot(*d, k), 0); gap = max(gap, abs(r.mean() - np.mean(stored[f"shot{k}"])))
        rows += [dict(split=split, tag=tag, seed=int(seed[1:]), k=k, cls=c, acc=round(float(a), 3)) for c, a in zip(make_splits()[split]["unseen"], r)]
    return rows, gap


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--arch", default="ResNet18"); p.add_argument("--workers", type=int, default=32); a = p.parse_args()
    fs = sorted(x for s in ("S2", "S3") for x in glob.glob(f"{RUNS}/{s}_{a.arch}_*/features.npz"))
    with get_context("spawn").Pool(a.workers) as pool: out = pool.map(one, fs, chunksize=1)
    d = pd.DataFrame([r for rows, _ in out for r in rows]); d.to_csv(f"{RESULTS}/shots_per_class_{a.arch}.csv", index=False)
    print(len(fs), "encoders; largest difference to the stored balanced accuracy:", round(max(g for _, g in out), 3), "points")
    print(d.groupby(["split", "cls", "k"]).acc.mean().unstack().round(1).to_string())
