"""Experiment 3: versions of one architecture trained on 18 classes of a driving dataset, tested on the 5 unseen classes.
Shows the stored results for nuImages and for nuScenes (whichever exist)."""
import os, sys
import altair as alt, numpy as np, pandas as pd, streamlit as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiment3_nuimages_unseen_classes")
sys.path.insert(0, os.path.join(EXP, "analysis"))
import analyze as A  # noqa: E402

INK2 = "#666666"
SERIES = [("seen_test_acc", "Seen-class accuracy (baseline)", "#257de0"), ("PR", "Participation ratio", "#f47230"),
          ("PR_class", "Per-class participation ratio", "#00b894"), ("RankMe", "RankMe", "#f2a600"),
          ("NumRank_class", "Per-class numerical rank", "#ee7fac"), ("NC1", "NC1", "#008a17")]
ALL = SERIES[:4] + [("NumRank", "Numerical rank", None)] + SERIES[4:]
DATASETS = {"nuImages": "results", "nuScenes": "results_nuscenes"}
SCOPES = {"S2 + S3 (test splits)": ["S2", "S3"], "S1 (development, random classes)": ["S1"], "S2 (random classes)": ["S2"], "S3 (new type of object)": ["S3"]}
UNSEEN = dict(S1="adult pedestrian, personal mobility, barrier, car, construction vehicle",
              S2="construction worker, bicycle rack, car, motorcycle, truck",
              S3="barrier, debris, pushable / pullable object, traffic cone, bicycle rack")


def available(folder):
    d = os.path.join(EXP, folder, "runs")
    return os.path.isdir(d) and any(f.endswith(".json") for f in os.listdir(d))


@st.cache_data
def load(folder, k, arch, stamp):
    """Encoders, pairs of versions of the same architecture, and the NC1 direction fitted on split S1."""
    A.RESULTS = os.path.join(EXP, folder)
    df = A.load(f"shot{k}" if k else "full", arch); p = A.pairs(df, "enc"); p = p[p.same_arch & ~p.same_setting]
    s1 = p[(p.split == "S1") & p.counted]
    nc1 = 1 if len(s1) and A.sel_acc(s1, "NC1", 1) >= 50 else -1
    return df, p, nc1


@st.cache_data
def controls(folder, stamp):
    f = os.path.join(EXP, folder, "controls.csv")
    return pd.read_csv(f) if os.path.exists(f) else None


def acc(q, key, nc1):
    return A.sel_acc(q, key, nc1 if key == "NC1" else 1) if len(q) else np.nan


st.title("Experiment 3: versions of one encoder on driving data")
st.caption("ResNet18 and VGG16 are each trained from scratch in 24 versions (training length, learning rate, weight decay, recipe; 3 seeds) "
           "on 18 of the 23 object classes. The 5 unseen classes are then tested with a linear probe that gets k labelled crops per class. "
           "A selector looks only at the seen classes and has to say which of two versions is better on the unseen ones.")

have = [n for n, f in DATASETS.items() if available(f)]
if not have:
    st.warning("No results found yet. Run the experiment first (see the experiment's README)."); st.stop()
c1, c2, c3, c4 = st.columns([1, 1.2, 1.6, 1.4])
ds = c1.radio("Dataset", list(DATASETS), index=list(DATASETS).index(have[0]))
if ds not in have:
    st.info(f"The {ds} results are not available yet."); st.stop()
folder = DATASETS[ds]; stamp = os.path.getmtime(os.path.join(EXP, folder, "runs"))
archs = sorted(A_arch for A_arch in load(folder, 5, None, stamp)[0].arch.unique())
arch_opt = (["Both (compared inside each)"] if len(archs) > 1 else []) + archs
arch_sel = c2.radio("Architecture", arch_opt); arch = None if arch_sel.startswith("Both") else arch_sel
scope_name = c3.radio("Class split", list(SCOPES)); splits = SCOPES[scope_name]
k = c4.select_slider("Labelled crops per unseen class (k)", options=A.SHOTS, value=5)
df, p, nc1 = load(folder, k, arch, stamp)
q = p[p.split.isin(splits) & p.counted]; d = df[df.split.isin(splits)]
with st.expander("What the splits and the data are"):
    st.markdown("\n".join(f"- **{s}** unseen classes: {u}" for s, u in UNSEEN.items()))
    st.markdown("- **nuImages**: 2D boxes drawn by annotators. **nuScenes**: 3D boxes projected into the camera images (at least 60% visible, "
                "up to 10 crops per object). Crops are 64 x 64. Train and test crops come from different drives.\n"
                "- A pair of versions counts only if its gap in unseen-class accuracy is larger than training-seed noise.\n"
                "- NC1's direction (higher or lower is better) is fitted on split S1; all other selectors use 'higher is better'.")

st.subheader("Result")
if not len(q):
    st.info("No pair of versions differs by more than seed noise for this choice."); st.stop()
base = acc(q, "seen_test_acc", nc1); geo = [(key, name) for key, name, _ in ALL if key != "seen_test_acc"]
best_key, best_name = max(geo, key=lambda x: acc(q, x[0], nc1))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Seen-class accuracy picks the better version", f"{base:.1f}%", f"{len(q):,} pairs", delta_color="off")
m2.metric("Best geometry marker", f"{acc(q, best_key, nc1):.1f}%", best_name, delta_color="off")
m3.metric("Ceiling", f"{acc(q, 'ceiling', nc1):.1f}%", "truth known from other seeds", delta_color="off")
m4.metric("Coin flip", "50%", "chance level", delta_color="off")

st.subheader("Selection accuracy by selector")
st.caption(f"Share of pairs where the selector picks the version with the higher unseen-class accuracy ({k}-shot probe). Dashed line: 50%.")
r = pd.DataFrame([dict(Selector=name + (" (lower is better)" if key == "NC1" and nc1 < 0 else ""), acc=acc(q, key, nc1),
                       kind="Source accuracy" if key == "seen_test_acc" else "Geometry marker") for key, name, _ in ALL])
r["label"] = r.acc.map("{:.1f}%".format)
b = alt.Chart(r).encode(y=alt.Y("Selector:N", sort="-x", title=None, axis=alt.Axis(labelLimit=330)))
bars = b.mark_bar(cornerRadiusEnd=4, height=18).encode(
    x=alt.X("acc:Q", title="Picks the better version (% of pairs)", scale=alt.Scale(domain=[0, 100])),
    color=alt.Color("kind:N", scale=alt.Scale(domain=["Geometry marker", "Source accuracy"], range=["#257de0", "#f47230"]), legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("Selector"), alt.Tooltip("label", title="Selection accuracy")])
rule = alt.Chart(pd.DataFrame(dict(x=[50]))).mark_rule(strokeDash=[4, 4], color="#888").encode(x="x:Q")
st.altair_chart((bars + b.mark_text(align="left", dx=5).encode(x="acc:Q", text="label:N") + rule).properties(height=34 * len(r) + 60), width="stretch")

st.subheader("How the result depends on k")
st.caption("Selection accuracy of each selector when the probe gets k labelled crops per unseen class. Grey dashed: ceiling.")
rows = []
for kk in A.SHOTS:
    _, pk, n1 = load(folder, kk, arch, stamp); qk = pk[pk.split.isin(splits) & pk.counted]
    if not len(qk): continue
    for key, name, _ in SERIES: rows.append(dict(k=kk, Selector=name, acc=acc(qk, key, n1), pairs=len(qk)))
    rows.append(dict(k=kk, Selector="Ceiling", acc=acc(qk, "ceiling", n1), pairs=len(qk)))
t = pd.DataFrame(rows); names = [n for _, n, _ in SERIES]
x = alt.X("k:Q", scale=alt.Scale(type="log"), axis=alt.Axis(values=A.SHOTS, format="d"), title="Labelled crops per unseen class (k)")
tip = [alt.Tooltip("Selector"), alt.Tooltip("k", title="k"), alt.Tooltip("acc", title="Selection accuracy (%)", format=".1f"), alt.Tooltip("pairs", title="Pairs", format=",")]
lines = alt.Chart(t[t.Selector != "Ceiling"]).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60, filled=True)).encode(
    x=x, y=alt.Y("acc:Q", title="Selection accuracy (%)", scale=alt.Scale(domain=[0, 100])),
    color=alt.Color("Selector:N", scale=alt.Scale(domain=names, range=[c for _, _, c in SERIES]), legend=alt.Legend(orient="top", title=None, columns=3, labelLimit=260)),
    shape=alt.Shape("Selector:N", scale=alt.Scale(domain=names), legend=None), tooltip=tip)
ceil = alt.Chart(t[t.Selector == "Ceiling"]).mark_line(strokeWidth=1.5, strokeDash=[6, 3], color=INK2).encode(x=x, y="acc:Q", tooltip=tip)
half = alt.Chart(pd.DataFrame(dict(y=[50]))).mark_rule(strokeDash=[4, 4], color="#bbb").encode(y="y:Q")
st.altair_chart((half + ceil + lines).properties(height=380), width="stretch")
with st.expander("Table behind this chart"):
    st.dataframe(t.pivot(index="Selector", columns="k", values="acc").round(1).reindex(names + ["Ceiling"]), width="stretch")

st.subheader("Unseen-class accuracy against k")
st.caption("Balanced accuracy on the 5 unseen classes (chance 20%). Trained: mean of the 24 versions; the band runs from the lowest to the highest version.")
ctrl = controls(folder, stamp); arows = []
for ar in ([arch] if arch else archs):
    for kk in A.SHOTS:
        dk = load(folder, kk, ar, stamp)[0]; dk = dk[dk.split.isin(splits)]
        m = dk.groupby(["split", "tag"]).truth.mean().groupby("tag").mean()
        arows.append(dict(k=kk, Series=f"Trained {ar}", acc=m.mean(), lo=m.min(), hi=m.max()))
        if ctrl is not None:
            c = ctrl[ctrl.split.isin(splits)]
            u = c[c.control == f"untrained {ar}"][f"shot{kk}"]
            if len(u): arows.append(dict(k=kk, Series=f"Untrained {ar}", acc=u.mean(), lo=np.nan, hi=np.nan))
if ctrl is not None:
    c = ctrl[ctrl.split.isin(splits) & (ctrl.control == "raw pixels")]
    arows += [dict(k=kk, Series="Raw pixels", acc=c[f"shot{kk}"].mean(), lo=np.nan, hi=np.nan) for kk in A.SHOTS]
a = pd.DataFrame(arows); order = list(dict.fromkeys(a.Series)); pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
band = alt.Chart(a.dropna(subset=["lo"])).mark_area(opacity=0.15).encode(x=x, y=alt.Y("lo:Q"), y2="hi:Q",
    color=alt.Color("Series:N", scale=alt.Scale(domain=order, range=pal[:len(order)]), legend=None))
al = alt.Chart(a).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60, filled=True)).encode(
    x=x, y=alt.Y("acc:Q", title="Unseen-class balanced accuracy (%)", scale=alt.Scale(zero=False)),
    color=alt.Color("Series:N", scale=alt.Scale(domain=order, range=pal[:len(order)]), legend=alt.Legend(orient="top", title=None, labelLimit=260)),
    shape=alt.Shape("Series:N", scale=alt.Scale(domain=order), legend=None),
    tooltip=[alt.Tooltip("Series"), alt.Tooltip("k", title="k"), alt.Tooltip("acc", title="Accuracy (%)", format=".1f"),
             alt.Tooltip("lo", title="Lowest version", format=".1f"), alt.Tooltip("hi", title="Highest version", format=".1f")])
st.altair_chart((band + al).properties(height=360), width="stretch")

st.subheader("One selector against unseen-class accuracy")
st.caption("One point per version (mean of 3 seeds), per class split. Colour: learning rate and weight decay. Shape: training length.")
sel = st.radio("Horizontal axis", [n for _, n, _ in ALL], horizontal=True); xk = {n: key for key, n, _ in ALL}[sel]
g = d.groupby(["split", "arch", "tag", "recipe", "epochs", "lr", "wd"])[[xk, "truth", "seen_test_acc"] if xk != "seen_test_acc" else [xk, "truth"]].mean().reset_index()
g["Optimiser"] = "lr " + g.lr.map("{:g}".format) + ", wd " + g.wd.map("{:g}".format); g["Epochs"] = g.epochs.astype(str)
g["Recipe"] = g.recipe.map({"R1": "R1 basic", "R2": "R2 strong"}); g["Panel"] = g.split + " " + g.arch
opt = sorted(g.Optimiser.unique())
sc = alt.Chart(g).mark_point(size=90, filled=True, stroke="white", strokeWidth=1).encode(
    x=alt.X(f"{xk}:Q", title=sel, scale=alt.Scale(zero=False)), y=alt.Y("truth:Q", title=f"Unseen-class accuracy, {k}-shot (%)", scale=alt.Scale(zero=False)),
    color=alt.Color("Optimiser:N", scale=alt.Scale(domain=opt, range=["#257de0", "#f47230", "#00b894", "#f2a600"][:len(opt)]), legend=alt.Legend(orient="top")),
    shape=alt.Shape("Epochs:N", scale=alt.Scale(domain=["5", "20", "60"], range=["circle", "triangle-up", "square"]), legend=alt.Legend(orient="top")),
    tooltip=[alt.Tooltip("arch", title="Architecture"), alt.Tooltip("split", title="Split"), "Recipe", "Epochs", "Optimiser",
             alt.Tooltip(xk, title=sel, format=".2f"), alt.Tooltip("truth", title="Unseen-class acc.", format=".1f")])
st.altair_chart(sc.properties(height=300, width=330).facet(facet=alt.Facet("Panel:N", title=None), columns=3).resolve_scale(x="independent", y="independent"))

with st.expander("All versions (mean over 3 seeds and over the selected splits)"):
    tt = d.groupby(["arch", "recipe", "epochs", "lr", "wd"]).agg(seen=("seen_test_acc", "mean"), unseen=("truth", "mean"), PR=("PR", "mean"), PR_class=("PR_class", "mean"),
        RankMe=("RankMe", "mean"), NumRank_class=("NumRank_class", "mean"), NC1=("NC1", "mean")).round(2).reset_index().sort_values(["arch", "unseen"], ascending=[True, False])
    st.dataframe(tt.rename(columns=dict(arch="Architecture", recipe="Recipe", epochs="Epochs", lr="Learning rate", wd="Weight decay", seen="Seen-class acc.",
        unseen=f"Unseen-class acc. ({k}-shot)", PR="Participation ratio", PR_class="Per-class PR", NumRank_class="Per-class numerical rank")), width="stretch", hide_index=True)
