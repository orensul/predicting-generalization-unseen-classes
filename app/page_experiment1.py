"""Streamlit page for experiment 1: is ImageNet accuracy a reliable way to pick the encoder?
Reads the cached results in ../experiment1_pretrained_imagenet/results (no GPU)."""
import glob, json, os
import altair as alt, numpy as np, pandas as pd, streamlit as st

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiment1_pretrained_imagenet", "results")
BLUE, ORANGE = "#257de0", "#f47230"
DS = dict(dtd="DTD (textures)", fgvc_aircraft="FGVC Aircraft", flowers102="Flowers-102", food101="Food-101",
          ham10000="HAM10000 (skin lesions)", oxford_pets="Oxford Pets", stanford_cars="Stanford Cars")


@st.cache_data
def load():
    R = {}
    for f in sorted(glob.glob(f"{OUT}/*__V?.json")):
        r = json.load(open(f)); R[(r["arch"], r["version"])] = r
    rows = []
    for a in sorted({k[0] for k in R}):
        v1, v2 = R[(a, "V1")], R[(a, "V2")]
        for ds in v1["probe"]:
            s1, s2 = np.array(v1["probe"][ds]["paper_seeds"]), np.array(v2["probe"][ds]["paper_seeds"])
            rows.append(dict(arch=a, dataset=DS[ds], top1_v1=v1["imagenet_top1"], top1_v2=v2["imagenet_top1"],
                             paper_v1=s1.mean(), paper_v2=s2.mean(), std_v1=v1["probe"][ds]["std"], std_v2=v2["probe"][ds]["std"],
                             clear=abs(s2.mean() - s1.mean()) > 2 * np.sqrt(s1.var(ddof=1) / 3 + s2.var(ddof=1) / 3)))
    M = {}
    for (a, v) in R:
        f2, f1 = f"{OUT}/{a}__{v}.imnet2.json", f"{OUT}/{a}__{v}.imnet.json"
        M[(a, v)] = json.load(open(f2 if os.path.exists(f2) else f1))["imagenet_markers"]
    return pd.DataFrame(rows), M


d, MARK = load()
st.title("Experiment 1: is source accuracy a reliable way to pick an encoder?")
st.caption("Reproduction of Experiment 2 of Chou et al., ICLR 2026 (Section 4, pretrained-weight selection). Oren Sultan.")

c1, c2 = st.columns(2)
probe = c1.radio("Linear-probe recipe", ["Paper-style", "Standard"], horizontal=True,
                 help="Paper-style: the recipe that follows the paper's description, mean of 3 seeds. Standard: our usual probe (standardized features, Adam).")
only_clear = c2.toggle("Only pairs whose gap is larger than probe-seed noise (2 SE)", value=False,
                       disabled=probe == "Standard", help="Uses the 3 seeds of the paper-style probe.")
k = "paper" if probe == "Paper-style" else "std"
d = d.assign(acc_v1=d[f"{k}_v1"], acc_v2=d[f"{k}_v2"]); d["gap"] = d.acc_v2 - d.acc_v1
if only_clear and k == "paper": d = d[d.clear]
d["v2_better"] = d.gap > 0
n, hit = len(d), int(d.v2_better.sum())

st.subheader("The question")
st.markdown(
    "Each architecture has two released ImageNet weight versions, **V1** and **V2**. V2 has the higher ImageNet top-1 for "
    f"all {d.arch.nunique()} architectures (by {(d.top1_v2 - d.top1_v1).groupby(d.arch).first().mean():.1f} points on average), so "
    "**selecting by source accuracy always picks V2**. We freeze each encoder, train a linear probe on a new dataset with new "
    "classes, and check which version actually transfers better.")

st.subheader("Result")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy-based choice is correct (ours)", f"{100 * hit / n:.1f}%", f"{hit} of {n} pairs", delta_color="off")
m2.metric("Same number in the paper", "37.2%", "67 of 180 pairs", delta_color="off")
m3.metric("Coin flip", "50%", "chance level", delta_color="off")
m4.metric("Mean transfer change, V1 to V2", f"{d.gap.mean():+.2f} pts", "despite higher ImageNet accuracy", delta_color="off")
st.markdown(f"**Choosing the encoder with the higher source accuracy is right in {100 * hit / n:.1f}% of cases, worse than a coin flip.** "
            "Source accuracy is not a reliable predictor of performance on unseen classes.")

st.subheader("By target dataset")
st.caption("Share of architectures where V2, the higher-accuracy version, transfers better. Dashed line: 50%.")
g = d.groupby("dataset").agg(pct=("v2_better", lambda x: 100 * x.mean()), wins=("v2_better", "sum"), n=("v2_better", "size"),
                             mean_gap=("gap", "mean")).reset_index()
g["label"] = g.wins.astype(int).astype(str) + " of " + g.n.astype(str)
base = alt.Chart(g).encode(y=alt.Y("dataset:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)))
bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=18).encode(
    x=alt.X("pct:Q", title="V2 transfers better (% of architectures)", scale=alt.Scale(domain=[0, 100])),
    tooltip=[alt.Tooltip("dataset", title="Dataset"), alt.Tooltip("label", title="V2 better"),
             alt.Tooltip("pct", title="Share (%)", format=".0f"), alt.Tooltip("mean_gap", title="Mean V2 - V1 (pts)", format="+.2f")])
txt = base.mark_text(align="left", dx=5).encode(x="pct:Q", text="label:N")
rule = alt.Chart(pd.DataFrame(dict(x=[50]))).mark_rule(strokeDash=[4, 4], color="#888").encode(x="x:Q")
st.altair_chart((bars + txt + rule).properties(height=270), width='stretch')

st.subheader("By architecture")
st.caption("Mean change in transfer accuracy from V1 to V2 over the target datasets, in points. Left of zero: the higher-accuracy version transfers worse.")
t = d.groupby("arch").agg(mean_gap=("gap", "mean"), wins=("v2_better", "sum"), n=("v2_better", "size"),
                          top1_v1=("top1_v1", "first"), top1_v2=("top1_v2", "first")).reset_index()
t["top1_gain"] = t.top1_v2 - t.top1_v1
t["Transfer"] = np.where(t.mean_gap > 0, "V2 transfers better", "V1 transfers better")
t["label"] = t.wins.astype(int).astype(str) + " of " + t.n.astype(str) + " datasets"
tips = [alt.Tooltip("arch", title="Architecture"), alt.Tooltip("mean_gap", title="Mean V2 - V1 transfer (pts)", format="+.2f"),
        alt.Tooltip("label", title="V2 better on"), alt.Tooltip("top1_gain", title="ImageNet top-1 gain (pts)", format="+.2f")]
SCALE = alt.Scale(domain=["V2 transfers better", "V1 transfers better"], range=[BLUE, ORANGE])
color = alt.Color("Transfer:N", scale=SCALE,
                  legend=alt.Legend(orient="top", title=None))
a1, a2 = st.columns([3, 2])
a1.altair_chart(alt.Chart(t).mark_bar(cornerRadiusEnd=4, height=13).encode(
    y=alt.Y("arch:N", sort=alt.SortField("mean_gap", order="descending"), title=None, axis=alt.Axis(labelLimit=200)),
    x=alt.X("mean_gap:Q", title="Mean transfer change, V2 - V1 (points)"), color=color, tooltip=tips).properties(height=520),
    width='stretch')
rho = t.top1_gain.corr(t.mean_gap, method="spearman")
a2.markdown(f"**Does a bigger ImageNet gain mean better transfer?** No: Spearman {rho:+.2f} across architectures.")
zero = alt.Chart(pd.DataFrame(dict(y=[0]))).mark_rule(color="#888").encode(y="y:Q")
a2.altair_chart((zero + alt.Chart(t).mark_circle(size=90, stroke="white", strokeWidth=1).encode(
    x=alt.X("top1_gain:Q", title="ImageNet top-1 gain, V2 - V1 (points)"),
    y=alt.Y("mean_gap:Q", title="Mean transfer change, V2 - V1 (points)"), color=alt.Color("Transfer:N", scale=SCALE, legend=None),
    tooltip=tips)).properties(height=400), width='stretch')
st.markdown(f"V2 transfers worse on average for **{int((t.mean_gap < 0).sum())} of {len(t)}** architectures.")

st.subheader("Do simple geometry baselines do better?")
st.markdown("Each marker is computed on **ImageNet validation features only** (the source data). It predicts the version with the "
            "**larger** value: a higher effective dimension, or less collapsed classes, should transfer better.")
SETTINGS = {"All 50,000 validation images": "full", "2 random classes x 50 images, 100 repeats (the paper's sampling)": "pair",
            "10 images per class": "sub10"}
setting = SETTINGS[st.radio("Images used for the markers", list(SETTINGS), horizontal=True)]
GEO = [("pr", "Participation ratio"), ("pr_avg", "Per-class participation ratio"), ("rankme", "RankMe"),
       ("nr1e1", "Numerical rank (threshold 10%)"), ("nr1e2", "Numerical rank (threshold 1%)"), ("nr", "Numerical rank (threshold 0.1%)"),
       ("nr1e1_avg", "Per-class numerical rank (10%)"), ("nc1", "Neural collapse NC1 (higher = less collapsed)")]
archs = sorted(d.arch.unique()); rows = []
def score(name, diff_by_arch, kind):
    """diff_by_arch: marker(V2) - marker(V1) per architecture. Verdict only where the two values differ."""
    x = d.assign(md=d.arch.map(diff_by_arch)); v = x[x.md != 0]
    ok = (np.sign(v.md) == np.sign(v.gap))
    r = dict(Marker=name, kind=kind, acc=100 * ok.mean() if len(v) else np.nan, correct=int(ok.sum()), verdicts=len(v), pairs=len(x),
             v2_larger=int(sum(diff_by_arch[a] > 0 for a in archs)), tied=int(sum(diff_by_arch[a] == 0 for a in archs)))
    for ds, g in v.groupby("dataset"): r[ds] = 100 * (np.sign(g.md) == np.sign(g.gap)).mean()
    rows.append(r)
score("ImageNet top-1 accuracy", {a: 1.0 for a in archs}, "Source accuracy")
for key, name in GEO:
    if all(key in MARK[(a, v)][setting] for a in archs for v in ("V1", "V2")):
        score(name, {a: MARK[(a, "V2")][setting][key] - MARK[(a, "V1")][setting][key] for a in archs}, "Geometry marker")
score("Always pick V1 (no marker)", {a: -1.0 for a in archs}, "Reference")
best = d.assign(s=np.sign(d.gap)).groupby("arch").s.sum().abs()
ceiling = 100 * ((best + d.groupby("arch").size()) / 2).sum() / len(d)
r = pd.DataFrame(rows); none = r[r.acc.isna()].Marker.tolist(); r = r.dropna(subset=["acc"])
r["label"] = r.acc.map("{:.1f}%".format) + "  (" + r.correct.astype(str) + " of " + r.verdicts.astype(str) + ")"
r["note"] = np.where(r.tied > 0, r.tied.astype(str) + " architectures tied, no verdict", "verdict on all pairs")
order = r.sort_values("acc", ascending=False).Marker.tolist()
gb = alt.Chart(r).encode(y=alt.Y("Marker:N", sort=order, title=None, axis=alt.Axis(labelLimit=330)))
gbar = gb.mark_bar(cornerRadiusEnd=4, height=18).encode(
    x=alt.X("acc:Q", title="Picks the better-transferring version (% of pairs with a verdict)", scale=alt.Scale(domain=[0, 100])),
    color=alt.Color("kind:N", scale=alt.Scale(domain=["Geometry marker", "Source accuracy", "Reference"], range=[BLUE, ORANGE, "#9c9c9c"]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("Marker"), alt.Tooltip("label", title="Correct"), alt.Tooltip("note", title="Coverage"),
             alt.Tooltip("v2_larger", title="Architectures where V2 has the larger value (of 25)")])
gtxt = gb.mark_text(align="left", dx=5).encode(x="acc:Q", text="label:N")
grule = alt.Chart(pd.DataFrame(dict(x=[50]))).mark_rule(strokeDash=[4, 4], color="#888").encode(x="x:Q")
st.altair_chart((gbar + gtxt + grule).properties(height=34 * len(r) + 60), width='stretch')
st.caption(f"Dashed line: 50%. A marker makes one choice per architecture and applies it to every target dataset, so the best possible "
           f"score for any such rule is {ceiling:.1f}%. Markers that saturate (same value for V1 and V2) give no verdict on those "
           "architectures; hover a bar for coverage. For NC1 the opposite direction (lower is better) scores 100% minus the value shown.")
if none:
    st.caption("No verdict at all (identical value for V1 and V2 in every architecture): " + "; ".join(none) + ".")
with st.expander("Per-dataset accuracy and coverage (table)"):
    cols = ["Marker", "acc", "verdicts", "pairs", "v2_larger", "tied"] + sorted(DS.values())
    st.dataframe(r.sort_values("acc", ascending=False)[[c for c in cols if c in r]].rename(columns=dict(
        acc="Accuracy (%)", verdicts="Pairs with verdict", pairs="All pairs", v2_larger="Archs. with larger value for V2",
        tied="Archs. tied")).round(1), width='stretch', hide_index=True)

st.subheader("Setup and differences from the paper")
st.markdown(
    "- **Models:** 25 torchvision architectures with both weight versions (the paper uses 20 and does not list them).\n"
    "- **Target datasets:** 7 of the paper's 9. iNaturalist 2018 and Places365 are not included.\n"
    "- **Ground truth:** frozen encoder, linear probe on the target training set, accuracy on the target test set.\n"
    "- **Geometry markers:** fp64, definitions as in the paper's repository. Numerical rank counts singular values of the centred "
    "features above the given fraction of the largest one. NC1 = tr(within-class cov. x pseudo-inverse of between-class cov.) / classes.\n"
    "- **Not shown here:** the paper's GLUE rule (73.0% in the paper) needs a package that is not public.")
with st.expander("All pairs (table)"):
    st.dataframe(d[["arch", "dataset", "top1_v1", "top1_v2", "acc_v1", "acc_v2", "gap", "v2_better"]].rename(columns=dict(
        arch="Architecture", dataset="Dataset", top1_v1="ImageNet top-1 V1", top1_v2="ImageNet top-1 V2", acc_v1="Transfer acc. V1",
        acc_v2="Transfer acc. V2", gap="V2 - V1", v2_better="V2 better")).round(2), width='stretch', hide_index=True)
