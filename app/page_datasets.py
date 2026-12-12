"""Dataset viewer: browse the images used in both experiments."""
import glob, io, json, os, re
import numpy as np, pandas as pd, pyarrow.parquet as pq, streamlit as st
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PT = os.path.join(ROOT, "data", "pretrained")
HAM = dict(akiec="Actinic keratoses", bcc="Basal cell carcinoma", bkl="Benign keratosis", df="Dermatofibroma", mel="Melanoma",
           nv="Melanocytic nevi", vasc="Vascular lesions")
# name -> (label, role, {split: parquet prefixes})
PARQUET = {
    "imagenet_val": ("ImageNet-1k validation", "Experiment 1: source data (markers are computed here)", {"validation": ["validation"]}),
    "dtd": ("DTD (textures)", "Experiment 1: target", {"train": ["train", "validation"], "test": ["test"]}),
    "fgvc_aircraft": ("FGVC Aircraft", "Experiment 1: target", None),
    "flowers102": ("Flowers-102", "Experiment 1: target", {"train": ["train", "validation"], "test": ["test"]}),
    "food101": ("Food-101", "Experiment 1: target", {"train": ["train"], "test": ["validation"]}),
    "ham10000": ("HAM10000 (skin lesions)", "Experiment 1: target", {"all unique images": ["train", "validation", "test"]}),
    "oxford_pets": ("Oxford Pets", "Experiment 1: target", {"train": ["train"], "test": ["test"]}),
    "stanford_cars": ("Stanford Cars", "Experiment 1: target", {"train": ["train"], "test": ["test"]}),
}
CIFAR = "CIFAR-100 (seen / unseen class splits)"


@st.cache_data(show_spinner="Indexing dataset...")
def index(name):
    """One row per image: split, class name, and where to find it (file + row group + row, or a path)."""
    if name == "fgvc_aircraft":
        import torchvision
        rows = []
        for split, tv in [("train", "trainval"), ("test", "test")]:
            ds = torchvision.datasets.FGVCAircraft(os.path.join(PT, name), split=tv, annotation_level="variant", download=False)
            rows += [dict(split=split, cls=ds.classes[l], file=f, rg=-1, row=-1) for f, l in zip(ds._image_files, ds._labels)]
        return pd.DataFrame(rows)
    rows = []
    col = "dx" if name == "ham10000" else "label"
    for split, prefixes in PARQUET[name][2].items():
        for pre in prefixes:
            for f in sorted(glob.glob(os.path.join(PT, name, "data", f"{pre}-*.parquet"))):
                pf = pq.ParquetFile(f); names = None
                md = pf.schema_arrow.metadata or {}
                if b"huggingface" in md:
                    names = json.loads(md[b"huggingface"])["info"]["features"].get("label", {}).get("names")
                if name == "dtd":
                    txt = open(os.path.join(PT, "dtd", "README.md")).read()
                    names = [m[1] for m in sorted(re.findall(r"'(\d+)': (\w+)", txt), key=lambda m: int(m[0]))][:47]
                for rg in range(pf.num_row_groups):
                    t = pf.read_row_group(rg, columns=[col] + (["image_id"] if name == "ham10000" else []))
                    ids = t.column("image_id").to_pylist() if name == "ham10000" else None
                    for i, l in enumerate(t.column(col).to_pylist()):
                        c = HAM.get(l, l) if name == "ham10000" else (names[l] if names else str(l))
                        rows.append(dict(split=split, cls=c.replace("_", " "), file=f, rg=rg, row=i, uid=ids[i] if ids else len(rows)))
    d = pd.DataFrame(rows)
    return d.drop_duplicates("uid").reset_index(drop=True)          # HAM10000: the mirror repeats images across its splits


def fetch(sel):
    """PIL images for the selected index rows; each needed row group is read once."""
    out = {}
    for (f, rg), g in sel.groupby(["file", "rg"]):
        if rg < 0:
            for i in g.index: out[i] = Image.open(f).convert("RGB")
            continue
        col = pq.ParquetFile(f).read_row_group(int(rg), columns=["image"]).column(0)
        for i, r in zip(g.index, g.row):
            out[i] = Image.open(io.BytesIO(col[int(r)].as_py()["bytes"])).convert("RGB")
    return [out[i] for i in sel.index]


def grid(images, captions, ncol=6, size=None):
    cols = st.columns(ncol)
    for i, (im, cap) in enumerate(zip(images, captions)):
        if size: im = im.resize((size, size), Image.NEAREST)
        cols[i % ncol].image(im, caption=cap, width='stretch')


@st.cache_data
def cifar():
    tr, te = np.load(os.path.join(ROOT, "data", "cifar100_train.npz")), np.load(os.path.join(ROOT, "data", "cifar100_test.npz"))
    feats = json.loads(pq.read_schema(os.path.join(ROOT, "data/hf_raw/c100_train.parquet")).metadata[b"huggingface"])["info"]["features"]
    sp = json.load(open(os.path.join(ROOT, "experiment2_cifar100_unseen_classes", "training", "splits.json")))
    return dict(train=(tr["images"], tr["labels"]), test=(te["images"], te["labels"])), feats["fine_label"]["names"], feats["coarse_label"]["names"], sp


st.title("Dataset viewer")
st.caption("The images behind both experiments. In every case the encoder is frozen and a linear probe is trained on the unseen classes.")
choices = {v[0]: k for k, v in PARQUET.items()} | {CIFAR: "cifar"}
name = choices[st.selectbox("Dataset", list(choices))]

if name != "cifar":
    label, role, _ = PARQUET[name]
    ix = index(name)
    st.markdown(f"**{label}.** {role}.")
    m = st.columns(2 + ix.split.nunique())
    m[0].metric("Classes", f"{ix.cls.nunique():,}"); m[1].metric("Images", f"{len(ix):,}")
    for c, (s, n) in zip(m[2:], ix.groupby("split").size().items()): c.metric(f"Split: {s}", f"{n:,}")
    if name == "ham10000":
        st.caption("For the probe, the 10,015 unique images are re-split 80/20 by lesion, because the public mirror's splits overlap.")
    c1, c2, c3 = st.columns([2, 1, 1])
    classes = sorted(ix.cls.unique())
    cls = c1.selectbox("Class", ["Random sample of all classes"] + classes)
    split = c2.selectbox("Split", sorted(ix.split.unique()))
    n = c3.select_slider("Images", [6, 12, 18, 24], value=12)
    if "seed" not in st.session_state: st.session_state.seed = 0
    if st.button("Show other images"): st.session_state.seed += 1
    pool = ix[ix.split == split]
    rng = np.random.default_rng(st.session_state.seed)
    if cls == "Random sample of all classes":
        # take the sample from one stored chunk of the file, so only one chunk has to be read
        key = pool[["file", "rg"]].drop_duplicates().sample(1, random_state=int(rng.integers(1 << 30))).iloc[0]
        pool = pool[(pool.file == key.file) & (pool.rg == key.rg)] if key.rg >= 0 else pool
    else:
        pool = pool[pool.cls == cls]
    sel = pool.sample(min(n, len(pool)), random_state=int(rng.integers(1 << 30)))
    with st.spinner("Loading images..."):
        grid(fetch(sel), [c.split(",")[0] for c in sel.cls])
    with st.expander(f"Images per class ({split})"):
        st.dataframe(ix[ix.split == split].groupby("cls").size().rename("Images").rename_axis("Class").reset_index(), width='stretch', hide_index=True)
else:
    data, fine, coarse, sp = cifar(); f2c = np.array(sp["fine_to_coarse"])
    st.markdown("**CIFAR-100.** Experiment 2. 100 classes in 20 superclasses, 500 train and 100 test images per class (32 x 32 pixels). "
                "Encoders are trained on the seen classes only; the linear probe and its test use the unseen classes.")
    SP = {"S1: 50 random classes seen (development)": "S1", "S2: 50 random classes seen (test, near)": "S2",
          "S3: 10 whole superclasses seen (test, far)": "S3"}
    s = sp[SP[st.radio("Class split", list(SP), horizontal=True)]]
    tab = pd.DataFrame(dict(Superclass=[coarse[c] for c in range(20)],
                            Seen=[", ".join(fine[k] for k in s["seen"] if f2c[k] == c) for c in range(20)],
                            Unseen=[", ".join(fine[k] for k in s["unseen"] if f2c[k] == c) for c in range(20)]))
    both = int(((tab.Seen != "") & (tab.Unseen != "")).sum())
    m = st.columns(3); m[0].metric("Seen classes", len(s["seen"])); m[1].metric("Unseen classes", len(s["unseen"]))
    m[2].metric("Superclasses with both seen and unseen classes", f"{both} of 20")
    st.dataframe(tab.rename(columns=dict(Seen="Seen classes (encoder training, markers)", Unseen="Unseen classes (linear probe only)")), width='stretch', hide_index=True)
    c1, c2, c3 = st.columns([2, 1, 1])
    group = c1.radio("Show images from", ["Seen classes", "Unseen classes"], horizontal=True)
    ids = s["seen"] if group.startswith("Seen") else s["unseen"]
    cls = c2.selectbox("Class", ["One image per class"] + [fine[k] for k in ids])
    split = c3.selectbox("Split", ["train", "test"])
    if "seed" not in st.session_state: st.session_state.seed = 0
    if st.button("Show other images"): st.session_state.seed += 1
    X, y = data[split]; rng = np.random.default_rng(st.session_state.seed)
    if cls == "One image per class":
        pick = [int(rng.choice(np.where(y == k)[0])) for k in ids]
    else:
        pick = rng.choice(np.where(y == fine.index(cls))[0], 20, replace=False).tolist()
    grid([Image.fromarray(X[i]) for i in pick], [f"{fine[y[i]]} ({coarse[f2c[y[i]]]})" for i in pick], ncol=10, size=96)
