"""Dataset viewer for experiment 3: the object crops of nuImages and nuScenes."""
import os, sys
import altair as alt, numpy as np, pandas as pd, streamlit as st
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiment3_nuimages_unseen_classes", "training"))
import nuim_common as C  # noqa: E402

DATA = {"nuImages": ("nuimages_crops", C.NUIM, "2D boxes drawn by the annotators. Train = official train images, val = official val images."),
        "nuScenes": ("nuscenes_crops", C.NUSC, "3D boxes projected into the six camera images (at least 60% visible, at most 10 crops per object). "
                                                "Drives are split 80 / 20 into train and val.")}
SEEN, UNSEEN = "#257de0", "#f47230"
short = lambda c: c.split(".", 1)[-1].replace("_", " ").replace(".", ", ")


@st.cache_data(show_spinner="Reading the crop table...")
def meta(folder):
    m = pd.read_csv(os.path.join(ROOT, "data", folder, "meta.csv"), keep_default_na=False)
    m["Class"] = m.cls.map(short)
    return m


@st.cache_resource
def crops(folder):
    return np.load(os.path.join(ROOT, "data", folder, "X.npy"), mmap_mode="r")


def before_after(root, r):
    """The camera image with the box drawn, and the box cut out at its original resolution."""
    im = Image.open(os.path.join(root, r.file)).convert("RGB"); cut = im.crop((int(r.x0), int(r.y0), int(r.x1), int(r.y1)))
    ImageDraw.Draw(im).rectangle((r.x0, r.y0, r.x1, r.y1), outline=(244, 114, 48), width=6)
    return im, cut


st.title("Dataset viewer: nuImages and nuScenes object crops")
st.caption("The crops behind experiment 3. Encoders are trained on the seen classes; the unseen classes are only used for the probe.")
have = [n for n, (f, _, _) in DATA.items() if os.path.exists(os.path.join(ROOT, "data", f, "meta.csv"))]
if not have:
    st.warning("No crops found. Run data_prep/make_crops.py (nuImages) or data_prep/make_crops_nuscenes.py (nuScenes) first."); st.stop()
c1, c2 = st.columns([1, 2])
ds = c1.radio("Dataset", have, horizontal=True); folder, root, note = DATA[ds]
splits = C.make_splits()
SPL = {"S1 (random classes, development)": "S1", "S2 (random classes)": "S2", "S3 (new type of object)": "S3"}
sp = SPL[c2.radio("Class split (which 5 classes are unseen)", list(SPL), horizontal=True)]
m = meta(folder); X = crops(folder); unseen = set(splits[sp]["unseen"])
m = m.assign(Role=np.where(m.cls.isin(unseen), "Unseen", "Seen"))
m["removed"] = (m.Role == "Seen") & m.overlap.map(lambda o: any(c in unseen for c in o.split("|")) if o else False)

st.markdown(f"**{ds}.** {note} Crops are the boxes with a short side of at least 40 pixels, resized to 64 x 64 with grey padding.")
k = st.columns(5)
k[0].metric("Crops", f"{len(m):,}"); k[1].metric("Train crops", f"{(m.subset == 'train').sum():,}"); k[2].metric("Val crops", f"{(m.subset == 'val').sum():,}")
k[3].metric("Drives (train / val)", f"{m[m.subset == 'train'].log.nunique()} / {m[m.subset == 'val'].log.nunique()}")
k[4].metric("Classes", f"{m.cls.nunique()}")
st.markdown(f"**Unseen classes in {sp}:** " + ", ".join(short(c) for c in splits[sp]["unseen"]) + ".")

st.subheader("Crops per class")
st.caption("Stored crops per class (after the per-class limit). Orange: the 5 unseen classes of the selected split. Hover for train / val counts.")
t = m.groupby(["Class", "Role"]).agg(Crops=("cls", "size"), Train=("subset", lambda s: (s == "train").sum()), Val=("subset", lambda s: (s == "val").sum()),
                                      Removed=("removed", "sum")).reset_index()
if "instance" in m: t = t.merge(m.groupby("Class").instance.nunique().rename("Objects").reset_index())
tips = [alt.Tooltip("Class"), "Role", alt.Tooltip("Crops", format=","), alt.Tooltip("Train", format=","), alt.Tooltip("Val", format=","),
        alt.Tooltip("Removed", title="Seen crops removed (show an unseen object)", format=",")] + ([alt.Tooltip("Objects", title="Distinct objects", format=",")] if "Objects" in t else [])
bar = alt.Chart(t).mark_bar(cornerRadiusEnd=4, height=14).encode(
    y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("Crops:Q", title="Crops"),
    color=alt.Color("Role:N", scale=alt.Scale(domain=["Seen", "Unseen"], range=[SEEN, UNSEEN]), legend=alt.Legend(orient="top", title=None)), tooltip=tips)
st.altair_chart(bar.properties(height=22 * len(t) + 40), width="stretch")
with st.expander("Table"):
    st.dataframe(t.sort_values("Crops", ascending=False), width="stretch", hide_index=True)

st.subheader("Browse the crops")
f1, f2, f3, f4 = st.columns([2.2, 1, 1.6, 1])
label = {f"{r.Class}  ({r.Role.lower()}, {r.Crops:,})": r.Class for r in t.sort_values(["Role", "Crops"], ascending=[False, False]).itertuples()}
pick = f1.selectbox("Class", ["All unseen classes", "All seen classes"] + list(label))
subset = f2.selectbox("Images", ["train", "val"])
FILT = {"All crops": None, "Only seen-class crops removed by the overlap filter": True, "Only crops that are kept": False}
filt = FILT[f3.selectbox("Overlap filter", list(FILT))]
n = f4.select_slider("Crops shown", [12, 24, 36, 48], value=24)
pool = m[m.subset == subset]
pool = pool[pool.Role == "Unseen"] if pick == "All unseen classes" else pool[pool.Role == "Seen"] if pick == "All seen classes" else pool[pool.Class == label[pick]]
if filt is not None: pool = pool[pool.removed == filt]
if "seed3" not in st.session_state: st.session_state.seed3 = 0
b1, b2 = st.columns([1, 5])
if b1.button("Show other crops"): st.session_state.seed3 += 1
b2.caption(f"{len(pool):,} crops match. A seen-class crop is removed from training when an unseen-class object covers more than 5% of it.")
if not len(pool):
    st.info("No crops match this choice."); st.stop()
sel = pool.sample(min(n, len(pool)), random_state=st.session_state.seed3)
cols = st.columns(12)
for i, r in enumerate(sel.itertuples()):
    cols[i % 12].image(Image.fromarray(np.asarray(X[r.Index])).resize((128, 128), Image.NEAREST),
                       caption=f"{i + 1}. {r.Class}" + (" (removed)" if r.removed else ""), width="stretch")

st.subheader("Before and after the crop")
st.caption("Before: the original camera image, with the object's box in orange. Cut out: the pixels inside the box. After: the 64 x 64 image "
           "that the encoder gets (long side resized to 64, the rest filled with grey), enlarged here. The numbers match the grid above.")
g1, g2 = st.columns(2)
first = g1.number_input("Start at crop number", 1, len(sel), 1) - 1
rows = g2.select_slider("Crops to compare", [1, 2, 4, 6, 8, 12], value=4)
W = [3.2, 1, 1]
for col, h in zip(st.columns(W), ["Before: camera image", "Cut out: the box", "After: 64 x 64 input"]): col.markdown(f"**{h}**")
for i in range(first, min(first + rows, len(sel))):
    r = sel.iloc[i]; a, b, c = st.columns(W)
    c.image(Image.fromarray(np.asarray(X[r.name])).resize((320, 320), Image.NEAREST), caption="64 x 64 px" + (" (removed from training)" if r.removed else ""), width="stretch")
    if not os.path.exists(os.path.join(root, r.file)):
        a.info(f"The original image is not on this machine ({r.file}).")
    else:
        whole, cut = before_after(root, r)
        a.image(whole, caption=f"{i + 1}. {r.Class} ({r.Role.lower()}, {r.subset}), {r.file.split('/')[1]}, {r.location}", width="stretch", output_format="JPEG")
        b.image(cut, caption=f"{cut.width} x {cut.height} px", width="stretch")
    with a.expander("Details"):
        info = dict(Class=r.cls, Drive=r.log, File=r.file,
                    **({"Other classes covering more than 5% of the crop": r.overlap.replace("|", ", ")} if r.overlap else {}),
                    **({"Visibility label": {"3": "60-80%", "4": "80-100%"}.get(str(r.visibility), str(r.visibility))} if "visibility" in sel else {}))
        st.dataframe(pd.DataFrame(info.items(), columns=["Field", "Value"]), width="stretch", hide_index=True)
