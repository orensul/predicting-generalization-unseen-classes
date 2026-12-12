"""Extra checks: other ground truths, train-image markers, pairs with similar source accuracy, no VGG19.
  python robustness_checks.py     (S2+S3, individual encoders; prints P2 / P3 selection accuracy)"""
import itertools
import analyze_pairs as A
for truth, src in [("acc50", "test"), ("acc10", "test"), ("knn50", "test"), ("acc50", "train")]:
    df = A.load(src); p = A.pairs(df, truth, "enc"); sign = {k: 1 for k in A.MAIN + A.CTRL}; sign["NC1"] = -1
    q = p[p.split.isin(["S2", "S3"]) & p.counted]
    print(f"\n{truth}/{src} (P2, P3):", {k: (round(A.sel_acc(q[q.P2], k, sign[k]), 1), round(A.sel_acc(q, k, sign[k]), 1)) for k in A.MAIN})
    if (truth, src) != ("acc50", "test"): continue
    d = df.set_index("name")
    p["dsrc"] = [abs(d.loc[a, "seen_test_acc"] - d.loc[b, "seen_test_acc"]) for _, g in df.groupby("split") for a, b in itertools.combinations(g.name, 2)]
    for lo, hi in [(0, 1), (0, 2), (2, 5), (5, 100)]:
        for name, qq in [("P2", p[p.P2]), ("P3", p)]:
            qq = qq[qq.split.isin(["S2", "S3"]) & qq.counted & (qq.dsrc >= lo) & (qq.dsrc < hi)]
            print(f"seen-acc gap {lo}-{hi} {name} n={len(qq)}", {k: round(A.sel_acc(qq, k, sign[k]), 1) for k in A.MAIN})
            if hi <= 2 and name == "P2": print("   architecture pairs:", sorted(set(tuple(sorted((a.split('_')[0], b.split('_')[0]))) for a, b in zip(qq.ca, qq.cb))))
    for name, qq in [("P2", p[p.P2]), ("P3", p)]:
        qq = qq[qq.split.isin(["S2", "S3"]) & qq.counted & ~qq.ca.str.startswith("VGG19") & ~qq.cb.str.startswith("VGG19")]
        print("no VGG19", name, len(qq), {k: round(A.sel_acc(qq, k, sign[k]), 1) for k in A.MAIN})
