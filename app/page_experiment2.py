"""Experiment 2: encoders trained on seen CIFAR-100 classes, evaluated on unseen classes."""
import itertools, os, sys
import altair as alt, numpy as np, pandas as pd, streamlit as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiment2_cifar100_unseen_classes", "analysis"))
BLUE, ORANGE = "#257de0", "#f47230"
ARCH_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]      # fixed order, one per architecture
ARCHS = ["ResNet18", "ResNet50", "VGG13", "VGG19", "MobileNet", "DenseNet121"]
MARKERS = [("seen_test_acc", "Seen-class test accuracy"), ("PR", "Participation ratio"), ("PR_class", "Per-class participation ratio"),
           ("RankMe", "RankMe"), ("NumRank", "Numerical rank (threshold 0.1%)"), ("NumRank_class", "Per-class numerical rank"),
           ("NC1", "Neural collapse NC1 (lower is better)")]
SIGN = {k: 1 for k, _ in MARKERS}; SIGN["NC1"] = -1           # NC1 sign fitted on the development split S1


@st.cache_data
def load(truth):
    import analyze_pairs as A
    df = A.load("test"); p = A.pairs(df, truth, "enc")
    d = df.set_index("name")
    p["src_gap"] = [abs(d.loc[a, "seen_test_acc"] - d.loc[b, "seen_test_acc"]) for _, g in df.groupby("split") for a, b in itertools.combinations(g.name, 2)]
    return df, p


def acc(q, k):
    s = (SIGN[k] * q[k].values + 1) / 2
    return 100 * s.mean() if len(q) else np.nan


st.title("Experiment 2: encoders we trained on half of the CIFAR-100 classes")
st.caption("Train on 50 seen classes, evaluate on the 50 unseen classes with a linear probe. 6 architectures x 2 recipes x 3 seeds x 3 class splits = 108 encoders.")

c1, c2, c3 = st.columns(3)
TRUTH = {"50-way linear probe": "acc50", "10-way linear probes (5 groups)": "acc10", "Cosine kNN": "knn50"}
truth = TRUTH[c1.radio("Ground truth on unseen classes", list(TRUTH))]
SPL = {"S2 + S3 (test splits)": ["S2", "S3"], "S1 (development, random classes)": ["S1"], "S2 (random classes, near)": ["S2"], "S3 (held-out superclasses, far)": ["S3"]}
splits = SPL[c2.radio("Class split", list(SPL))]
PS = {"All pairs": "P3", "Different architecture, same recipe": "P2", "Same architecture, basic vs strong recipe": "P1"}
pset = PS[c3.radio("Encoder pairs", list(PS))]
df, p = load(truth)
q = p[p.split.isin(splits) & p.counted & p[pset]]
d = df[df.split.isin(splits)]

st.subheader("Result")
sa, best_k = acc(q, "seen_test_acc"), max([k for k, _ in MARKERS[1:]], key=lambda k: acc(q, k))
m1, m2, m3 = st.columns(3)
m1.metric("Seen-class accuracy picks the better encoder", f"{sa:.1f}%", f"{len(q):,} pairs", delta_color="off")
m2.metric("Best geometry marker", f"{acc(q, best_k):.1f}%", dict(MARKERS)[best_k], delta_color="off")
m3.metric("Coin flip", "50%", "chance level", delta_color="off")
st.markdown("**Here source accuracy is the best predictor of unseen-class accuracy**, the opposite of Experiment 1. "
            "These encoders differ in seen-class accuracy by up to 13 points, so it carries real signal.")

st.subheader("Selection accuracy by marker")
st.caption("Share of encoder pairs where the marker picks the encoder with the higher unseen-class accuracy. Markers use seen-class test images only. Dashed line: 50%.")
r = pd.DataFrame([dict(Marker=n, acc=acc(q, k), kind="Source accuracy" if k == "seen_test_acc" else "Geometry marker") for k, n in MARKERS])
r["label"] = r.acc.map("{:.1f}%".format)
base = alt.Chart(r).encode(y=alt.Y("Marker:N", sort="-x", title=None, axis=alt.Axis(labelLimit=330)))
bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
    x=alt.X("acc:Q", title="Picks the better encoder (% of pairs)", scale=alt.Scale(domain=[0, 100])),
    color=alt.Color("kind:N", scale=alt.Scale(domain=["Geometry marker", "Source accuracy"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("Marker"), alt.Tooltip("label", title="Selection accuracy")])
rule = alt.Chart(pd.DataFrame(dict(x=[50]))).mark_rule(strokeDash=[4, 4], color="#888").encode(x="x:Q")
st.altair_chart((bars + base.mark_text(align="left", dx=5).encode(x="acc:Q", text="label:N") + rule).properties(height=34 * len(r) + 60), width='stretch')
st.caption("Each split has only 12 independent (architecture, recipe) candidates, so differences of a few points between markers are within noise.")

st.subheader("Seen-class accuracy against unseen-class accuracy")
st.caption("One point per encoder. Circle: basic recipe (R1). Triangle: strong recipe (R2, label smoothing + mixup/cutmix).")
dd = d.assign(Recipe=d.recipe.map({"R1": "R1 basic", "R2": "R2 strong"}), unseen=d[truth])
sel = st.radio("Horizontal axis", ["Seen-class test accuracy", "Participation ratio", "Per-class participation ratio"], horizontal=True)
xk = {"Seen-class test accuracy": "seen_test_acc", "Participation ratio": "PR", "Per-class participation ratio": "PR_class"}[sel]
sc = alt.Chart(dd).mark_point(size=90, filled=True, stroke="white", strokeWidth=1).encode(
    x=alt.X(f"{xk}:Q", title=sel, scale=alt.Scale(zero=False)), y=alt.Y("unseen:Q", title="Unseen-class accuracy (%)", scale=alt.Scale(zero=False)),
    color=alt.Color("arch:N", title="Architecture", scale=alt.Scale(domain=ARCHS, range=ARCH_COLORS)),
    shape=alt.Shape("Recipe:N", scale=alt.Scale(domain=["R1 basic", "R2 strong"], range=["circle", "triangle-up"])),
    tooltip=[alt.Tooltip("arch", title="Architecture"), "Recipe", alt.Tooltip("split", title="Split"), alt.Tooltip("seed", title="Seed"),
             alt.Tooltip("seen_test_acc", title="Seen-class test acc.", format=".1f"), alt.Tooltip("unseen", title="Unseen-class acc.", format=".1f"),
             alt.Tooltip("PR", title="Participation ratio", format=".1f"), alt.Tooltip("dim", title="Feature width")])
st.altair_chart(sc.properties(height=420), width='stretch')

st.subheader("When source accuracy cannot decide (post-hoc)")
st.caption("Pairs of different architectures with the same recipe, grouped by how far apart their seen-class accuracy is. Selection accuracy in %.")
q2 = p[p.split.isin(splits) & p.counted & p.P2]; rows = []
for lo, hi, name in [(0, 2, "Under 2 points"), (2, 5, "2 to 5 points"), (5, 100, "Over 5 points")]:
    g = q2[(q2.src_gap >= lo) & (q2.src_gap < hi)]
    rows.append({"Seen-accuracy gap": name, "Pairs": len(g)} | {n: round(acc(g, k), 1) for k, n in MARKERS})
st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
st.markdown("When seen-class accuracy is nearly tied it is close to chance, and the rank-type markers do well. This subset was chosen after "
            "seeing the results, and in most of these pairs the wider network is simply the better one, so it is a hypothesis, not a finding.")

with st.expander("All encoders (mean over 3 seeds)"):
    t = d.groupby(["split", "arch", "recipe"]).agg(width=("dim", "first"), seen_train=("seen_train_acc", "mean"), seen_test=("seen_test_acc", "mean"),
        unseen=(truth, "mean"), PR=("PR", "mean"), PR_class=("PR_class", "mean"), RankMe=("RankMe", "mean"), NumRank=("NumRank", "mean"), NC1=("NC1", "mean")).round(2).reset_index()
    st.dataframe(t.rename(columns=dict(split="Split", arch="Architecture", recipe="Recipe", width="Feature width", seen_train="Seen train acc.",
        seen_test="Seen test acc.", unseen="Unseen acc.", PR="Participation ratio", PR_class="Per-class PR", NumRank="Numerical rank")), width='stretch', hide_index=True)
