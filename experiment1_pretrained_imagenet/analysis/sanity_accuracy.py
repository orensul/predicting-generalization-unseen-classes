"""Sanity check: does higher ImageNet top-1 (V2 vs V1 weights) mean better transfer?
Uses the cached probes in ../results (no GPU).   python sanity_accuracy.py"""
import glob, json, os
import numpy as np, pandas as pd
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
R = {}
for f in sorted(glob.glob(f"{OUT}/*__V?.json")):
    if f.endswith(".imnet.json"): continue
    r = json.load(open(f)); r.update(json.load(open(f.replace(".json", ".imnet.json")))); R[(r["arch"], r["version"])] = r
rows = []
for a in sorted({k[0] for k in R}):
    v1, v2 = R[(a, "V1")], R[(a, "V2")]
    for ds in v1["probe"]:
        s1, s2 = np.array(v1["probe"][ds]["paper_seeds"]), np.array(v2["probe"][ds]["paper_seeds"])
        gap = s2.mean() - s1.mean(); se = np.sqrt(s1.var(ddof=1) / 3 + s2.var(ddof=1) / 3)
        rows.append(dict(arch=a, dataset=ds, top1_v1=v1["imagenet_top1"], top1_v2=v2["imagenet_top1"],
                         ours_v1=v1["imagenet_top1_ours"], ours_v2=v2["imagenet_top1_ours"], gap=gap, clear=abs(gap) > 2 * se,
                         gap_std=v2["probe"][ds]["std"] - v1["probe"][ds]["std"]))
d = pd.DataFrame(rows); n = len(d)
print(f"{d.arch.nunique()} architectures x {d.dataset.nunique()} datasets = {n} pairs")
print(f"V2 has higher ImageNet top-1 (torchvision): {(d.top1_v2 > d.top1_v1).groupby(d.arch).first().sum()}/{d.arch.nunique()} architectures; "
      f"measured by us: {(d.ours_v2 > d.ours_v1).groupby(d.arch).first().sum()}/{d.arch.nunique()}")
print(f"mean top-1 gain V1->V2: {(d.top1_v2 - d.top1_v1).groupby(d.arch).first().mean():.2f} points")
acc = lambda x: f"{(x > 0).sum()}/{len(x)} = {100 * (x > 0).mean():.1f}%"
print("\nSelect by ImageNet top-1 (= always V2) is correct in:")
print("  paper-style probe, all pairs:        ", acc(d.gap))
print("  paper-style probe, gap > 2 SE only:  ", acc(d[d.clear].gap))
print("  standard probe, all pairs:           ", acc(d.gap_std))
print(f"  mean transfer change V1->V2: {d.gap.mean():+.2f} points (paper-style), {d.gap_std.mean():+.2f} (standard)")
print("\nPer dataset (paper-style probe): V2 better / mean V2-V1 gap")
print(d.groupby("dataset").gap.agg(v2_better=lambda x: f"{(x > 0).sum()}/{len(x)}", mean_gap="mean").round(2).to_string())
print("\nPer architecture: top-1 gain, datasets (of 7) where V2 transfers better, mean gap")
t = d.groupby("arch").agg(top1_gain=("top1_v2", "first"), v1=("top1_v1", "first"), v2_better=("gap", lambda x: int((x > 0).sum())), mean_gap=("gap", "mean"))
t["top1_gain"] -= t.v1; print(t.drop(columns="v1").round(2).sort_values("mean_gap").to_string())
print(f"\nSpearman(top-1 gain, mean transfer gap) across architectures: {t.top1_gain.corr(t.mean_gap, method='spearman'):+.2f}")
