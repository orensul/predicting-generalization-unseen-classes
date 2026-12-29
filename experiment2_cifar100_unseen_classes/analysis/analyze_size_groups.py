"""Selection accuracy between encoders of similar size.

Architectures are grouped by backbone parameter count (common.SIZE_GROUPS); none of them is modified. A pair is
formed only inside a class split and inside a size group, so the two encoders never differ much in capacity.

  python analyze_size_groups.py [--truth acc50|acc10|knn50]
Reads ../results/*.json, prints the tables and writes ../results/summary_size_groups_<truth>.md.
Test splits S2 + S3, individual encoders, markers on seen-class test images. NC1: lower is better (sign fitted on
S1 in analyze_pairs.py). Brackets: 95% cluster bootstrap over (split, architecture-recipe) candidates.
"""
import argparse, sys, os
import numpy as np, pandas as pd
import analyze_pairs as A
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
from common import EXP, SIZE_GROUPS  # noqa: E402

KEYS = A.MAIN + ["PR_proj512", "PR_class_proj512", "RankMe_proj512"]
SIGN = {k: 1 for k in A.MAIN + A.CTRL}; SIGN["NC1"] = -1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="acc50"); a = ap.parse_args(); T = a.truth
    group = {arch: g for g, d in SIZE_GROUPS.items() for arch in d}
    params = {arch: n for d in SIZE_GROUPS.values() for arch, n in d.items()}
    df = A.load("test", archs=list(group)); df["group"] = df.arch.map(group); df["true_split"] = df.split
    L = []; P = L.append
    P(f"Truth: {T}. Markers on seen-class test images. Pairs only inside a split and a size group.\n")
    P("## Encoders (mean over 3 seeds and over the test splits S2, S3)\n")
    t = df[df.true_split.isin(["S2", "S3"])].groupby(["group", "arch", "recipe"]).agg(
        n=("name", "count"), width=("dim", "first"), seen_test=("seen_test_acc", "mean"), unseen=(T, "mean"), PR=("PR", "mean"),
        PR_class=("PR_class", "mean")).round(2).reset_index()
    t.insert(2, "params_M", t.arch.map(params)); t["group"] = pd.Categorical(t.group, list(SIZE_GROUPS))
    P(t.sort_values(["group", "params_M", "recipe"]).to_markdown(index=False))

    df["split"] = df.split + "|" + df.group                     # pairs() forms pairs inside each value of `split`
    p = A.pairs(df, T, "enc"); p["true_split"] = p.split.str.split("|").str[0]; p["group"] = p.split.str.split("|").str[1]
    p = p[p.true_split.isin(["S2", "S3"]) & p.counted]
    for title, col in [("different architecture, same recipe", "P2"), ("all pairs", "P3")]:
        scopes = [(g, p[(p.group == g) & p[col]]) for g in SIZE_GROUPS] + [("all groups", p[p[col]])]
        scopes = [(g, q) for g, q in scopes if len(q)]
        P(f"\n## Selection accuracy: {title}\n")
        P("| Selector | " + " | ".join(f"{g} ({len(q)} pairs)" for g, q in scopes) + " |"); P("|---|" + "---|" * len(scopes))
        for k in KEYS:
            cells = []
            for g, q in scopes:
                lo, hi = A.boot_ci(q, k, SIGN[k])
                cells.append(f"{A.sel_acc(q, k, SIGN[k]):.1f}% ({lo:.0f}-{hi:.0f})")
            P(f"| {A.LABEL[k]}{' (lower)' if SIGN[k] < 0 else ''} | " + " | ".join(cells) + " |")
    txt = "\n".join(L); print(txt)
    open(f"{EXP}/results/summary_size_groups_{T}.md", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
