"""Experiment 3: does a marker computed on the seen classes pick the encoder version that is better on the unseen classes?

Encoders of one architecture differ in training settings (epochs, learning rate, weight decay, recipe, seed).
The main comparison is between two versions of the same architecture; pairs of different architectures are reported separately.
  python analyze.py [--truth shot5|shot1|...|shot200|full] [--arch ResNet18] [--recipe R1]
Reads ../results/runs/*.json, writes ../results/all_runs.csv and ../results/summary_<truth>.md (also printed).
--recipe R1 is the robustness check on the 12 settings without label smoothing / mixup / cutmix (summary_<truth>_R1.md).
With EXP3_DATASET=nuscenes everything is read from and written to ../results_nuscenes/.
Truth: balanced accuracy on the 5 unseen classes; shot5 (default) = 5-shot probe, full = probe on up to 1,000 crops per class.
Pairs are formed inside a class split, between encoders with different settings. A pair counts only if its truth gap
is larger than training-seed noise: |gap| > 2 * sqrt(2) * s, where s is the pooled standard deviation of the truth
between seeds of the same setting in that split (settings averaged over seeds: |gap| > 2 standard errors of the gap).
Directions are fixed in advance (higher = better) except NC1, whose sign is fitted on split S1 and frozen.
S1 is the development split; results are reported on S2 + S3. Brackets: 95% cluster bootstrap over (split, setting).
"Ceiling" is a selector that knows the truth of the same two settings from the other training seeds.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "training"))
from nuim_common import DATASET, RESULTS  # noqa: E402   (EXP3_DATASET=nuscenes selects the nuScenes results)
MARKERS = ["seen_test_acc", "seen_test_bal_acc", "PR", "PR_class", "RankMe", "NumRank", "NumRank_class", "NC1"]
LABEL = dict(seen_test_acc="Baseline: seen-class test accuracy", seen_test_bal_acc="Baseline: seen-class balanced accuracy",
             PR="Participation ratio", PR_class="Per-class participation ratio", RankMe="RankMe", NumRank="Numerical rank",
             NumRank_class="Per-class numerical rank", NC1="NC1", ceiling="Ceiling (truth from the other seeds)")
HP = ["recipe", "epochs", "lr", "wd"]
SHOTS = [1, 2, 5, 10, 20, 50, 100, 200]
TRUTH = dict({f"shot{k}": f"shot{k}" for k in SHOTS}, full="probe_bal")


def load(truth="shot5", arch=None, recipe=None):
    """One row per encoder. arch / recipe: keep one architecture / one recipe (default: all)."""
    rows = []
    for p in sorted(glob.glob(f"{RESULTS}/runs/*.json")):
        r = json.load(open(p))
        if (arch and r["arch"] != arch) or (recipe and r["recipe"] != recipe): continue
        row = {k: r[k] for k in ["name", "split", "arch", "tag", "seed"] + HP + ["seen_test_acc", "seen_test_bal_acc", "seen_train_acc", "knn_bal"]}
        for t, k in TRUTH.items(): row[t] = np.mean(r[k])
        row["truth"] = row[truth]
        row.update({k: r["markers"][k] for k in MARKERS if k in r["markers"]})
        rows.append(row)
    df = pd.DataFrame(rows); df["cand"] = df.arch + "/" + df.tag
    g = df.groupby(["split", "cand"]).truth                     # ceiling: mean truth of the same setting over the other seeds
    df["ceiling"] = (g.transform("sum") - df.truth) / (g.transform("count") - 1)
    sd = df.groupby(["split", "arch", "cand"]).truth.var().groupby(["split", "arch"]).mean() ** 0.5     # pooled within-setting SD
    df["seed_sd"] = [sd[(s, a)] for s, a in zip(df.split, df.arch)]
    return df


def pairs(df, level):
    """One row per pair of encoders of the same split (same or different architecture).
    level='enc': individual encoders; 'cand': settings averaged over seeds."""
    keys = MARKERS + ["ceiling"]; out = []
    for sp, d in df.groupby("split"):
        if level == "cand":
            g = d.groupby("cand"); m = g[MARKERS + ["truth"]].mean()
            m["noise"] = g.truth.std(ddof=1) / np.sqrt(g.truth.count()); m["ceiling"] = np.nan
            for k in HP + ["arch"]: m[k] = g[k].first()
            m["cand"] = m.index; d = m
        else:
            d = d.assign(noise=d.seed_sd)
        d = d.reset_index(drop=True); i, j = np.triu_indices(len(d), 1)
        V = lambda k: d[k].values
        gap = V("truth")[i] - V("truth")[j]
        diff = np.stack([V(k)[i] != V(k)[j] for k in HP], 1); same_arch = V("arch")[i] == V("arch")[j]
        only = np.where(diff.sum(1) == 1, np.array(HP)[diff.argmax(1)], "")
        row = dict(split=sp, ca=V("cand")[i], cb=V("cand")[j], arch=V("arch")[i], gap=gap, same_arch=same_arch,
                   counted=np.abs(gap) > 2 * np.hypot(V("noise")[i], V("noise")[j]),
                   same_setting=same_arch & (diff.sum(1) == 0), only=np.where(same_arch, only, ""))
        for k in keys: row[k] = np.sign(V(k)[i] - V(k)[j]) * np.sign(gap)        # +1 agrees with truth when "higher is better"
        out.append(pd.DataFrame(row))
    return pd.concat(out, ignore_index=True)


def sel_acc(p, k, sign, w=None):
    s = (sign * p[k].values + 1) / 2                              # 1 correct, 0 wrong, 0.5 marker tie
    w = np.ones(len(p)) if w is None else w
    return 100 * (s * w).sum() / max(w.sum(), 1e-9)


def boot_ci(p, k, sign, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ka = (p.split + "/" + p.ca).values; kb = (p.split + "/" + p.cb).values
    by_split = {sp: sorted(set(g.split + "/" + g.ca) | set(g.split + "/" + g.cb)) for sp, g in p.groupby("split")}
    code = {c: i for i, c in enumerate(c for cs in by_split.values() for c in cs)}          # integer codes: the loop below is vectorised
    ia = np.array([code[x] for x in ka]); ib = np.array([code[x] for x in kb]); same = ia == ib
    idx = [np.array([code[c] for c in cs]) for cs in by_split.values()]
    s = (sign * p[k].values + 1) / 2
    vals = []
    for _ in range(n):
        cnt = np.zeros(len(code))
        for ix in idx: np.add.at(cnt, rng.choice(ix, len(ix)), 1)
        w = np.where(same, cnt[ia], cnt[ia] * cnt[ib])
        if w.sum() > 0: vals.append(100 * (s * w).sum() / w.sum())
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="shot5", choices=list(TRUTH))
    ap.add_argument("--arch", default=None, help="one architecture only (default: all, compared inside each architecture)")
    ap.add_argument("--recipe", default=None, choices=["R1", "R2"], help="one training recipe only (default: both)")
    a = ap.parse_args(); T = a.truth
    df = load(T, a.arch, a.recipe)
    if not (a.arch or a.recipe): df.drop(columns=["truth", "ceiling", "seed_sd", "cand"]).to_csv(f"{RESULTS}/all_runs.csv", index=False)
    archs = sorted(df.arch.unique())
    L = []; P = L.append
    P(f"Dataset: {DATASET}. Truth: {T}. Architectures: {', '.join(archs)}. {len(df)} encoders: " + ", ".join(f"{s} {n}" for s, n in df.groupby('split').size().items()) + ".")
    pall, pcand_all = pairs(df, "enc"), pairs(df, "cand")
    penc, pcand = pall[pall.same_arch], pcand_all[pcand_all.same_arch]
    s1 = penc[(penc.split == "S1") & penc.counted & ~penc.same_setting]
    sign = {k: 1 for k in MARKERS + ["ceiling"]}
    if len(s1): sign["NC1"] = 1 if sel_acc(s1, "NC1", 1) >= 50 else -1
    P(f"NC1 sign fitted on S1: {'higher' if sign['NC1'] > 0 else 'lower'} is better (S1 accuracy with 'higher': {sel_acc(s1, 'NC1', 1):.1f}%)" if len(s1) else "no S1 data")

    P("\n## Spread of the encoders (unseen-class accuracy, per split and architecture)\n")
    rows = []
    for (sp, ar), g in df.groupby(["split", "arch"]):
        m = g.groupby("tag").truth.mean()
        rows.append(dict(split=sp, arch=ar, encoders=len(g), settings=len(m), seen_min=g.seen_test_acc.min(), seen_max=g.seen_test_acc.max(),
                         lowest_setting=m.min(), highest_setting=m.max(), sd_between_settings=m.std(), sd_between_seeds=g.seed_sd.iloc[0]))
    P(pd.DataFrame(rows).round(2).to_markdown(index=False))
    P("\n## Encoder settings (mean over 3 seeds and over S2, S3), best first inside each architecture\n")
    t = df[df.split.isin(["S2", "S3"])].groupby(["arch"] + HP).agg(seen_test=("seen_test_acc", "mean"), unseen=("truth", "mean"), unseen_full=("full", "mean"),
        PR=("PR", "mean"), PR_class=("PR_class", "mean"), RankMe=("RankMe", "mean"), NumRank_class=("NumRank_class", "mean"), NC1=("NC1", "mean")).round(2).reset_index()
    P(t.sort_values(["arch", "unseen"], ascending=[True, False]).to_markdown(index=False))

    scopes = [("S1 (dev)", ["S1"]), ("S2 (random)", ["S2"]), ("S3 (new type)", ["S3"]), ("S2+S3 (test)", ["S2", "S3"])]

    def table(title, p, keys, ci):
        tot = p[~p.same_setting]; p = tot[tot.counted]
        sc = [(n, p[p.split.isin(s)], tot[tot.split.isin(s)]) for n, s in scopes]; sc = [x for x in sc if len(x[1])]
        P(f"\n## Selection accuracy, {title}\n")
        P("| Selector | " + " | ".join(f"{n} ({len(q)} of {len(t)} pairs)" for n, q, t in sc) + " |"); P("|---|" + "---|" * len(sc))
        for k in keys:
            cells = []
            for n, q, _ in sc:
                c = f"{sel_acc(q, k, sign[k]):.1f}%"
                if ci and k != "ceiling": lo, hi = boot_ci(q, k, sign[k]); c += f" ({lo:.0f}-{hi:.0f})"
                cells.append(c)
            P(f"| {LABEL[k]}{' (lower)' if sign[k] < 0 else ''} | " + " | ".join(cells) + " |")

    same = "two versions of the same architecture" if len(archs) > 1 else "two versions"
    table(f"individual encoders: {same}, gap larger than seed noise", penc, MARKERS + ["ceiling"], True)
    if len(archs) > 1:
        for ar in archs: table(f"individual encoders, {ar} only", penc[penc.arch == ar], MARKERS + ["ceiling"], True)
        table("individual encoders: one version of each architecture (different architectures)", pall[~pall.same_arch], MARKERS + ["ceiling"], True)
    table(f"settings averaged over 3 seeds: {same}", pcand, MARKERS, False)

    q = penc[penc.counted & penc.split.isin(["S2", "S3"]) & (penc.only != "")]
    names = dict(recipe="recipe (R1 vs R2)", epochs="epochs", lr="learning rate", wd="weight decay")
    hps = [h for h in HP if (q.only == h).any()]
    P("\n## Selection accuracy, individual encoders, S2+S3: counted pairs that differ in exactly one setting\n")
    P("| Selector | " + " | ".join(f"only {names[h]} ({int((q.only == h).sum())} pairs)" for h in hps) + " |"); P("|---|" + "---|" * len(hps))
    for k in MARKERS:
        P(f"| {LABEL[k]}{' (lower)' if sign[k] < 0 else ''} | " + " | ".join(f"{sel_acc(q[q.only == h], k, sign[k]):.1f}%" for h in hps) + " |")

    cand = df.groupby(["split", "arch", "tag"])[MARKERS + ["truth"]].mean().reset_index()
    groups = [(sp, ar) for sp in sorted(df.split.unique()) for ar in archs]; sub = lambda g: cand[(cand.split == g[0]) & (cand.arch == g[1])]
    head = "| Selector | " + " | ".join(f"{sp} {ar}" for sp, ar in groups) + " |"
    P("\n## Selection regret: points of unseen-class accuracy lost by picking the setting with the best selector value (seed-averaged settings)\n")
    P(head); P("|---|" + "---|" * len(groups))
    reg = lambda d, k: d.truth.max() - d.loc[(sign[k] * d[k]).idxmax(), "truth"]
    for k in MARKERS: P(f"| {LABEL[k]} | " + " | ".join(f"{reg(sub(g), k):.2f}" for g in groups) + " |")
    P("| Random pick (expected) | " + " | ".join(f"{sub(g).truth.max() - sub(g).truth.mean():.2f}" for g in groups) + " |")
    P("\n## Spearman correlation with unseen-class accuracy (seed-averaged settings)\n")
    P(head); P("|---|" + "---|" * len(groups))
    for k in MARKERS: P(f"| {LABEL[k]} | " + " | ".join(f"{spearmanr(sub(g)[k], sub(g).truth)[0]:+.2f}" for g in groups) + " |")
    txt = "\n".join(L); print(txt); open(f"{RESULTS}/summary_{T}{'_' + a.arch if a.arch else ''}{'_' + a.recipe if a.recipe else ''}.md", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
