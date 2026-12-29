"""Pairwise selection accuracy, selection regret and Spearman for seen-class markers vs unseen-class probe accuracy.

  python analyze_pairs.py [--truth acc50|acc10|knn50] [--src test|train]
Reads ../results/*.json, writes ../results/all_runs_<src>.csv and ../results/summary_<truth>_<src>.md (also printed).
Directions are fixed in advance (higher = better) except NC1, whose sign is fitted on S1 and frozen.
"""
import argparse, glob, itertools, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
from common import ARCHS, EXP  # noqa: E402

MAIN = ["seen_test_acc", "PR", "PR_class", "RankMe", "NumRank", "NumRank_class", "NC1"]
CTRL = ["PR_over_d", "PR_proj512", "PR_class_proj512", "RankMe_over_d", "RankMe_proj512"]
LABEL = dict(seen_test_acc="Seen-class test accuracy", PR="Participation ratio", PR_class="Per-class PR", RankMe="RankMe",
             NumRank="Numerical rank", NumRank_class="Per-class num. rank", NC1="NC1", PR_over_d="PR / width",
             PR_proj512="PR, projected to 512-d", PR_class_proj512="Per-class PR, projected to 512-d",
             RankMe_over_d="RankMe / width", RankMe_proj512="RankMe, projected to 512-d")


def load(src, results_dir="results", archs=ARCHS):
    """One row per encoder. archs: architectures to keep (default: the six original ones); None keeps all."""
    rows = []
    for p in sorted(glob.glob(f"{EXP}/{results_dir}/*.json")):
        r = json.load(open(p))
        if archs is not None and r["arch"] not in archs: continue
        row = {k: r[k] for k in ["name", "split", "arch", "recipe", "seed", "dim", "seen_test_acc", "seen_train_acc", "knn50"]}
        for t, k in [("acc50", "probe50"), ("acc10", "probe10")]:
            row[t] = np.mean(r[k]); row[t + "_se"] = np.std(r[k], ddof=1) / np.sqrt(len(r[k]))
        row["knn50_se"] = 0.0
        row.update(r[f"markers_{src}"])
        rows.append(row)
    df = pd.DataFrame(rows); df["cand"] = df.arch + "_" + df.recipe
    return df


def pairs(df, truth, level):
    """One row per pair inside a split. level='enc': individual encoders; 'cand': seed-averaged (arch, recipe)."""
    out = []
    for sp, d in df.groupby("split"):
        if level == "cand":
            g = d.groupby("cand")
            m = g[MAIN + CTRL + [truth]].mean()
            m[truth + "_se"] = g[truth].std(ddof=1) / np.sqrt(g[truth].count())
            m["arch"] = g.arch.first(); m["recipe"] = g.recipe.first(); m["cand"] = m.index
            d = m.reset_index(drop=True)
        d = d.reset_index(drop=True)
        for i, j in itertools.combinations(range(len(d)), 2):
            a, b = d.loc[i], d.loc[j]
            gap = a[truth] - b[truth]
            row = dict(split=sp, ca=a.cand, cb=b.cand, gap=gap, counted=abs(gap) > 2 * np.hypot(a[truth + "_se"], b[truth + "_se"]),
                       P1=a.arch == b.arch and a.recipe != b.recipe, P2=a.arch != b.arch and a.recipe == b.recipe, P3=True)
            for k in MAIN + CTRL:
                row[k] = np.sign(a[k] - b[k]) * np.sign(gap)      # +1 agrees with truth when "higher is better"
            out.append(row)
    return pd.DataFrame(out)


def sel_acc(p, k, sign, w=None):
    s = (sign * p[k].values + 1) / 2                              # 1 correct, 0 wrong, 0.5 marker tie
    w = np.ones(len(p)) if w is None else w
    return 100 * (s * w).sum() / max(w.sum(), 1e-9)


def boot_ci(p, k, sign, n=1000, seed=0):
    """Cluster bootstrap: resample (split, architecture-recipe) candidates; a pair's weight = product of counts."""
    rng = np.random.default_rng(seed)
    ka = (p.split + "/" + p.ca).values; kb = (p.split + "/" + p.cb).values
    by_split = {sp: sorted(set((g.split + "/" + g.ca)) | set(g.split + "/" + g.cb)) for sp, g in p.groupby("split")}
    vals = []
    for _ in range(n):
        cnt = {}
        for sp, cs in by_split.items():
            for c in rng.choice(cs, len(cs)): cnt[c] = cnt.get(c, 0) + 1
        w = np.array([cnt.get(x, 0) * cnt.get(y, 0) if x != y else cnt.get(x, 0) for x, y in zip(ka, kb)], float)
        if w.sum() > 0: vals.append(sel_acc(p, k, sign, w))
    return np.percentile(vals, [2.5, 97.5])


def regret(df, truth, k, sign):
    """Per (split, seed): pick the encoder with the best marker among the 12; regret in points."""
    r = []
    for _, d in df.groupby(["split", "seed"]):
        r.append(d[truth].max() - d.loc[(sign * d[k]).idxmax(), truth])
    return float(np.mean(r))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="acc50"); ap.add_argument("--src", default="test")
    a = ap.parse_args(); T = a.truth
    df = load(a.src); df.to_csv(f"{EXP}/results/all_runs_{a.src}.csv", index=False)
    L = []; P = L.append
    P(f"Truth: {T}. Markers on seen-class {a.src} images. {len(df)} encoders: " + ", ".join(f"{s} {n}" for s, n in df.groupby('split').size().items()))
    penc, pcand = pairs(df, T, "enc"), pairs(df, T, "cand")
    s1 = penc[(penc.split == "S1") & penc.counted]
    sign = {k: 1 for k in MAIN + CTRL}
    if len(s1): sign["NC1"] = 1 if sel_acc(s1, "NC1", 1) >= 50 else -1
    P(f"NC1 sign fitted on S1: {'higher' if sign['NC1'] > 0 else 'lower'} is better "
      f"(S1 accuracy with 'higher': {sel_acc(s1, 'NC1', 1):.1f}%)" if len(s1) else "no S1 data")

    P("\n## Encoder table (mean over 3 seeds)\n")
    t = df.groupby(["split", "arch", "recipe"]).agg(dim=("dim", "first"), seen_train=("seen_train_acc", "mean"), seen_test=("seen_test_acc", "mean"),
        unseen50=("acc50", "mean"), unseen50_sd=("acc50", "std"), unseen10=("acc10", "mean"), knn=("knn50", "mean"), PR=("PR", "mean"),
        PR_class=("PR_class", "mean"), RankMe=("RankMe", "mean"), NumRank=("NumRank", "mean"), NC1=("NC1", "mean")).round(2)
    P(t.to_markdown())

    for title, p in [("individual encoders", penc), ("seed-averaged candidates", pcand)]:
        for scope, splits in [("S1 (dev)", ["S1"]), ("S2 (near)", ["S2"]), ("S3 (far)", ["S3"]), ("S2+S3 (test)", ["S2", "S3"])]:
            q = p[p.split.isin(splits)]
            if not len(q): continue
            P(f"\n## Selection accuracy, {title}, {scope}\n")
            n = {s: (int(q[q[s]].counted.sum()), int(q[s].sum())) for s in ["P1", "P2", "P3"]}
            P("Pairs counted / total: " + ", ".join(f"{s} {c}/{tot}" for s, (c, tot) in n.items()) + "\n")
            P("| Marker | P1 same arch, R1 vs R2 | P2 different arch, same recipe | P3 all pairs |"); P("|---|---|---|---|")
            for k in MAIN + CTRL:
                cells = []
                for s in ["P1", "P2", "P3"]:
                    qq = q[q[s] & q.counted]
                    if not len(qq): cells.append("n/a"); continue
                    lo, hi = boot_ci(qq, k, sign[k]) if title.startswith("ind") else (np.nan, np.nan)
                    cells.append(f"{sel_acc(qq, k, sign[k]):.1f}%" + (f" ({lo:.0f}-{hi:.0f})" if np.isfinite(lo) else ""))
                P(f"| {LABEL[k]}{' (lower)' if sign[k] < 0 else ''} | " + " | ".join(cells) + " |")

    P("\n## Selection regret (points; pick 1 of 12 encoders per split and seed, mean over 3 seeds)\n")
    sps = sorted(df.split.unique())
    P("| Marker | " + " | ".join(sps) + " |"); P("|---|" + "---|" * len(sps))
    for k in MAIN + CTRL:
        P(f"| {LABEL[k]} | " + " | ".join(f"{regret(df[df.split == s], T, k, sign[k]):.2f}" for s in sps) + " |")
    P("| Random pick (expected) | " + " | ".join(f"{np.mean([d[T].max() - d[T].mean() for _, d in df[df.split == s].groupby('seed')]):.2f}" for s in sps) + " |")
    P("| Worst pick | " + " | ".join(f"{np.mean([d[T].max() - d[T].min() for _, d in df[df.split == s].groupby('seed')]):.2f}" for s in sps) + " |")

    P("\n## Spearman with unseen-class accuracy (all 36 encoders / mean of within-architecture)\n")
    P("| Marker | " + " | ".join(sps) + " |"); P("|---|" + "---|" * len(sps))
    for k in MAIN + CTRL:
        cells = []
        for s in sps:
            d = df[df.split == s]
            w = np.nanmean([spearmanr(g[k], g[T])[0] for _, g in d.groupby("arch") if len(g) > 2])
            cells.append(f"{spearmanr(d[k], d[T])[0]:+.2f} / {w:+.2f}")
        P(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    txt = "\n".join(L); print(txt)
    open(f"{EXP}/results/summary_{T}_{a.src}.md", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
