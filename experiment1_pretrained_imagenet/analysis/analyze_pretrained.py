"""
V1-vs-V2 selection (Chou et al., Sec. 4): for every architecture x downstream dataset, does the
marker computed on ImageNet val pick the weight version with the higher transfer probe accuracy?

Prediction = the version with the LARGER marker (higher effective dimension -> better transfer,
the paper's direction). Baseline = ImageNet top-1 (torchvision meta), which always picks V2.
Ties in probe accuracy (|diff| < 0.01 pp) are excluded.

  python analyze_pretrained.py [--target paper_mean|std]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results")


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "*__V?.json"))):
        r = json.load(open(f))
        for ext in (".imnet.json", ".imnet2.json"):          # imnet2 (imagenet_markers_extra.py) is a superset: adds NC1 and NR 10%
            fi = f.replace(".json", ext)
            if os.path.exists(fi):
                r.update(json.load(open(fi)))
        base = {"arch": r["arch"], "version": r["version"], "imagenet_top1": r["imagenet_top1"],
                "imagenet_top1_ours": r.get("imagenet_top1_ours", np.nan)}
        for setting, d in r.get("imagenet_markers", {}).items():
            for k, v in d.items():
                base[f"{k}_{setting}"] = v
        for ds, pr in r.get("probe", {}).items():
            rows.append(base | {"dataset": ds, "paper_mean": pr["paper_mean"], "std": pr["std"]})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="paper_mean", choices=["paper_mean", "std"])
    a = p.parse_args()
    pd.set_option("display.width", 250)
    df = load()
    markers = ["imagenet_top1"] + [c for c in df.columns if c.split("_")[-1] in ("sub10", "full", "pair")]
    w = df.pivot_table(index=["arch", "dataset"], columns="version", values=[a.target] + markers)
    w = w.dropna()
    gap = w[(a.target, "V2")] - w[(a.target, "V1")]
    keep = gap.abs() >= 0.01
    print(f"target={a.target}: {int(keep.sum())} arch x dataset pairs "
          f"({w.index.get_level_values(0).nunique()} archs), V2 better in {100 * (gap[keep] > 0).mean():.1f}%")
    out = []
    for m in markers:
        d = w[(m, "V2")] - w[(m, "V1")]
        ok = keep & (d != 0)
        acc = 100 * (np.sign(d[ok]) == np.sign(gap[ok])).mean()
        per_ds = {ds: 100 * (np.sign(d[ok & (w.index.get_level_values(1) == ds)]) ==
                             np.sign(gap[ok & (w.index.get_level_values(1) == ds)])).mean()
                  for ds in sorted(w.index.get_level_values(1).unique())}
        out.append({"marker": m, "selection_acc": acc, "n": int(ok.sum()), "frac_V2_larger": 100 * (d[ok] > 0).mean()}
                   | per_ds)
    res = pd.DataFrame(out).sort_values("selection_acc", ascending=False)
    print(res.to_string(index=False, float_format="%.1f"))
    res.to_csv(os.path.join(OUT, f"selection_{a.target}.csv"), index=False)
    print("\nper-dataset mean probe acc (V1 / V2):")
    print(df.pivot_table(index="dataset", columns="version", values=a.target).round(2).to_string())


if __name__ == "__main__":
    main()
