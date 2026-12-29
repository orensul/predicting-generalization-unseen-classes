"""Experiment 3, pairs of different architectures: does a selector pick the better of two encoders that are not versions
of the same model?

  python cross_arch.py [--truth shot5] [--min_bal 15]
Models: the five whose trainings all succeed (ResNet18, ResNet34, ResNet50, MobileNetV2, MobileNetV3L).
Pairs are formed inside a dataset, a split and a training seed. 'different': the two encoders have different
architectures. 'same': versions of one architecture (the main analysis, pooled over the five models, for reference).
A pair counts if its truth gap is larger than seed noise: |gap| > 2 * sqrt(s_a^2 + s_b^2), s = pooled standard
deviation between seeds of the encoder's architecture in that split. Reported: mean and standard deviation over the
3 seeds. The feature dimension differs between architectures (512, 1280 or 2048), so RankMe is also given divided by
the dimension and after a random projection to 512 dimensions. Writes ../results/cross_arch_<truth>.csv (both datasets).
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
ARCHS = ["ResNet18", "ResNet34", "ResNet50", "MobileNetV2", "MobileNetV3L"]
KEYS = ["seen_test_acc", "RankMe", "NumRank_class", "PR_class", "NumRank", "PR", "RankMe_over_d", "RankMe_proj512", "PR_class_proj512"]


def load(folder, truth, min_bal):
    rows = []
    for p in sorted(glob.glob(os.path.join(A.EXP, folder, "runs", "*.json"))):
        r = json.load(open(p))
        if r["arch"] not in ARCHS or r["seen_test_bal_acc"] < min_bal: continue
        rows.append(dict(split=r["split"], arch=r["arch"], tag=r["tag"], seed=r["seed"], dim=r["dim"], seen_test_acc=r["seen_test_acc"],
                         truth=np.mean(r[A.TRUTH[truth]]), **{k: r["markers"][k] for k in KEYS[1:]}))
    df = pd.DataFrame(rows)
    sd = df.groupby(["split", "arch", "tag"]).truth.var().groupby(["split", "arch"]).mean() ** 0.5
    df["seed_sd"] = [sd[(s, a)] for s, a in zip(df.split, df.arch)]
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="shot5"); ap.add_argument("--min_bal", type=float, default=15.0)
    a = ap.parse_args(); rows = []
    for ds, folder in [("nuImages", "results"), ("nuScenes", "results_nuscenes")]:
        df = load(folder, a.truth, a.min_bal)
        for sp, d in df.groupby("split"):
            if d.arch.nunique() < len(ARCHS): continue                     # splits that were not run for all five models
            res = {"same": [], "different": []}; cnt = {"same": [], "different": []}
            for _, e in d.groupby("seed"):
                e = e.reset_index(drop=True); i, j = np.triu_indices(len(e), 1)
                gap = e.truth.values[i] - e.truth.values[j]; s = e.seed_sd.values
                c = np.abs(gap) > 2 * np.hypot(s[i], s[j]); same = e.arch.values[i] == e.arch.values[j]
                for kind, m in [("same", c & same), ("different", c & ~same)]:
                    res[kind].append({k: 100 * ((np.sign(e[k].values[i] - e[k].values[j]) * np.sign(gap))[m] + 1).mean() / 2 for k in KEYS})
                    cnt[kind].append(m.sum())
            for kind in res:
                r = pd.DataFrame(res[kind]); row = dict(dataset=ds, split=sp, pairs=kind, encoders=len(d), counted=np.mean(cnt[kind]))
                for k in KEYS: row[k] = r[k].mean(); row[k + "_sd"] = r[k].std(ddof=1)
                rows.append(row)
    t = pd.DataFrame(rows); out = os.path.join(A.EXP, "results", f"cross_arch_{a.truth}.csv"); t.to_csv(out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    f = lambda k: t[k].map("{:.1f}".format) + "±" + t[k + "_sd"].map("{:.1f}".format)
    print(pd.concat([t[["dataset", "split", "pairs"]], t.counted.round(0).astype(int)] + [f(k).rename(k) for k in KEYS], axis=1).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
