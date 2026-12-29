"""Experiment 3 on the runs that trained properly: selection accuracy per model after removing failed trainings.

A run is a failed training if it diverged (no result file) or if its balanced accuracy on the seen-class test crops is
below --min_bal (default 15%; chance is 100/18 = 5.6%). The rule uses seen classes only.
  python working_runs.py [--min_bal 15] [--truth shot5]
Splits: S2 (random), S3 (new type: objects held out), and S4 / S5 (all vehicles / all humans held out) where they exist.
Pairs are formed inside a split and a training seed, between the remaining encoders of one architecture. A pair counts
if its truth gap is larger than seed noise (|gap| > 2*sqrt(2)*s, s recomputed on the remaining encoders).
Reported: mean and standard deviation over the 3 seeds. Writes working_runs_min<min_bal>.csv into both results folders' parent
(../results/working_runs_min<min_bal>.csv holds both datasets).
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
GEO = ["RankMe", "NumRank_class", "PR_class", "NumRank", "PR"]
KEYS = ["seen_test_acc"] + GEO
ARCHS = ["ResNet18", "ResNet34", "ResNet50", "MobileNetV2", "MobileNetV3L", "VGG16", "ViT-S"]
GRID = 24 * 3                                                    # encoders per model, split and dataset


def per_seed(d):
    """Selection accuracy of every selector in each seed of one (dataset, split, architecture)."""
    res, cnt = [], []
    for _, e in d.groupby("seed"):
        e = e.reset_index(drop=True); i, j = np.triu_indices(len(e), 1)
        gap = e.truth.values[i] - e.truth.values[j]; s = e.seed_sd.values
        c = np.abs(gap) > 2 * np.hypot(s[i], s[j])
        sg = {k: np.sign(e[k].values[i] - e[k].values[j]) * np.sign(gap) for k in KEYS}
        sg["vote"] = np.sign(sum(sg[k] for k in GEO))
        res.append({k: 100 * ((v[c] + 1) / 2).mean() if c.sum() else np.nan for k, v in sg.items()}); cnt.append(c.sum())
    return pd.DataFrame(res), cnt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min_bal", type=float, default=15.0)
    ap.add_argument("--truth", default="shot5"); a = ap.parse_args()
    rows = []
    for ds, folder in [("nuImages", "results"), ("nuScenes", "results_nuscenes")]:
        A.RESULTS = os.path.join(A.EXP, folder)
        full = A.load(a.truth)
        for arch in ARCHS:
            for sp in ["S2", "S3", "S4", "S5"]:                  # S4 / S5: the group hold-out splits, if they were run
                d0 = full[(full.arch == arch) & (full.split == sp)]
                if d0.empty: continue
                d = d0[d0.seen_test_bal_acc >= a.min_bal].copy()
                d["seed_sd"] = d.groupby("cand").truth.var().mean() ** 0.5          # pooled SD between seeds, kept runs only
                r, cnt = per_seed(d); m = d.groupby("tag").seen_test_acc.mean()
                row = dict(dataset=ds, split=sp, arch=arch, completed=len(d0), diverged=GRID - len(d0), low=len(d0) - len(d),
                           kept=len(d), settings=d.tag.nunique(), seeds_scored=int(r.seen_test_acc.notna().sum()),
                           counted=np.mean(cnt), seed_sd=d.seed_sd.iloc[0], seen_lo=m.min(), seen_hi=m.max(),
                           seen_bal_min=d.seen_test_bal_acc.min(), truth_lo=d.truth.min(), truth_hi=d.truth.max())
                for k in KEYS + ["vote"]: row[k] = r[k].mean(); row[k + "_sd"] = r[k].std(ddof=1)
                rows.append(row)
    t = pd.DataFrame(rows)
    out = os.path.join(A.EXP, "results", f"working_runs_min{a.min_bal:g}.csv"); t.to_csv(out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["dataset", "split", "arch", "diverged", "low", "kept", "settings", "seeds_scored", "counted", "seed_sd", "seen_lo", "seen_hi"]
    print(t[show].round(1).to_string(index=False))
    f = lambda k: t[k].map("{:.1f}".format) + "±" + t[k + "_sd"].map("{:.1f}".format)
    print(pd.concat([t[["dataset", "split", "arch"]]] + [f(k).rename(k) for k in KEYS + ["vote"]], axis=1).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
