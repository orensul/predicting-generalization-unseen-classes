"""Matched-source-accuracy experiment (ResNet18, AdamW lr x wd grid): do seen-class markers pick the encoder with the
higher unseen-class accuracy when source accuracy is (nearly) uninformative?

  python analyze_grid.py [--truth acc50] [--min_train 99]
Reads ../results_grid/*.json (produce them with: python ../linear_probing/eval_run.py --runs_dir ../runs_grid --out_dir ../results_grid). Directions fixed in advance (higher = better); NC1 sign fitted on S1 and frozen.
Prints: per-cell table, selection accuracy on all pairs, on pairs with close seen accuracy, Spearman, regret.
"""
import argparse, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import analyze_pairs as A

M = ["seen_test_acc", "PR", "PR_class", "RankMe", "NumRank", "NumRank_class", "NC1"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="acc50"); ap.add_argument("--min_train", type=float, default=99.0)
    a = ap.parse_args(); T = a.truth
    df = A.load("test", "results_grid")
    df["lr"] = df.recipe.str.extract(r"lr([\d.e-]+)-wd")[0].astype(float); df["wd"] = df.recipe.str.extract(r"wd([\d.e-]+)$")[0].astype(float)
    print(f"{len(df)} encoders; seen train acc >= {a.min_train}: {(df.seen_train_acc >= a.min_train).sum()}")
    print("\nPer (lr, wd) cell, mean over seeds and splits:")
    print(df.groupby(["lr", "wd"]).agg(n=("name", "size"), train=("seen_train_acc", "mean"), seen_test=("seen_test_acc", "mean"), unseen=(T, "mean"),
          PR=("PR", "mean"), PR_class=("PR_class", "mean"), RankMe=("RankMe", "mean"), NumRank=("NumRank", "mean"), NC1=("NC1", "mean")).round(2).to_string())
    for name, d in [("all encoders", df), (f"train acc >= {a.min_train} (paper's filter)", df[df.seen_train_acc >= a.min_train])]:
        print(f"\n===== {name}: per split n = {d.groupby('split').size().to_dict()}; seen test acc range "
              f"{d.seen_test_acc.min():.1f}-{d.seen_test_acc.max():.1f}, unseen range {d[T].min():.1f}-{d[T].max():.1f}")
        p = A.pairs(d, T, "enc"); ix = d.set_index("name")
        p["src_gap"] = [abs(ix.loc[x, "seen_test_acc"] - ix.loc[y, "seen_test_acc"]) for _, g in d.groupby("split") for x, y in itertools.combinations(g.name, 2)]
        sign = {k: 1 for k in A.MAIN + A.CTRL}
        s1 = p[(p.split == "S1") & p.counted]; sign["NC1"] = 1 if A.sel_acc(s1, "NC1", 1) >= 50 else -1
        print(f"NC1 sign from S1: {'higher' if sign['NC1'] > 0 else 'lower'} is better")
        rows = []
        for scope, q in [("S1 dev, all pairs", p[p.split == "S1"]), ("S2+S3, all pairs", p[p.split.isin(["S2", "S3"])]),
                         ("S2 all", p[p.split == "S2"]), ("S3 all", p[p.split == "S3"]),
                         ("S2+S3, seen gap < 1", p[p.split.isin(["S2", "S3"]) & (p.src_gap < 1)]),
                         ("S2+S3, seen gap < 2", p[p.split.isin(["S2", "S3"]) & (p.src_gap < 2)]),
                         ("S2+S3, seen gap >= 2", p[p.split.isin(["S2", "S3"]) & (p.src_gap >= 2)])]:
            q = q[q.counted]; r = dict(scope=scope, pairs=len(q))
            for k in M:
                lo, hi = A.boot_ci(q, k, sign[k], n=300) if len(q) and scope.startswith("S2+S3") else (np.nan, np.nan)
                r[k] = f"{A.sel_acc(q, k, sign[k]):.1f}" + (f" ({lo:.0f}-{hi:.0f})" if np.isfinite(lo) else "")
            rows.append(r)
        print(pd.DataFrame(rows).to_string(index=False))
        print("Spearman with unseen accuracy per split:", {k: [round(spearmanr(g[k], g[T])[0], 2) for _, g in d.groupby("split")] for k in M})
        print("Regret (points) per split, mean over seeds:", {k: [round(A.regret(d[d.split == s], T, k, sign[k]), 2) for s in sorted(d.split.unique())] for k in M},
              "random:", [round(np.mean([g[T].max() - g[T].mean() for _, g in d[d.split == s].groupby("seed")]), 2) for s in sorted(d.split.unique())])


if __name__ == "__main__":
    main()
