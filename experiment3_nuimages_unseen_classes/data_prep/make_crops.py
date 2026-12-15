"""Object crops of nuImages for experiment 3.

Reads the nuImages metadata (v1.0-train, v1.0-val) and images under NUIMAGES_ROOT (default ~/nuimages) and writes
  ../../data/nuimages_crops/X.npy      uint8 (n, 64, 64, 3): each box cropped, resized (long side 64) and padded with grey
  ../../data/nuimages_crops/meta.csv   one row per crop: class, subset (train / val), drive, image file, box, overlap
  ../results/class_counts.csv          boxes per class before and after the size filter and the per-class limit
Boxes are the 2D boxes drawn by the nuImages annotators. A box is used if its short side is at least 40 pixels.
At most 14,000 train and 2,500 val boxes per class are kept (random, seed 0); the splits apply their own smaller caps.
`overlap` lists the other classes whose boxes (of any size) cover more than 5% of the crop.

  python make_crops.py
"""
import collections, json, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
from nuim_common import CLASSES, CROPS, EXP, HOLDOUT_OK, MAX_OVERLAP, MIN_SIDE, NUIM, SIZE  # noqa: E402

KEEP = dict(train=14000, val=2500)


def boxes(version):
    L = lambda n: json.load(open(os.path.join(NUIM, version, n + ".json")))
    cat = {c["token"]: c["name"] for c in L("category")}
    logs = {l["token"]: l for l in L("log")}; sm = {s["token"]: s for s in L("sample")}
    sd = {d["token"]: d for d in L("sample_data") if d["is_key_frame"]}
    rows = []
    for o in L("object_ann"):
        c = cat[o["category_token"]]
        if c not in CLASSES: continue
        d = sd[o["sample_data_token"]]; l = logs[sm[d["sample_token"]]["log_token"]]; x0, y0, x1, y1 = o["bbox"]
        rows.append(dict(ann=o["token"], cls=c, subset=version.split("-")[1], log=l["logfile"], location=l["location"],
                         file=d["filename"], x0=x0, y0=y0, x1=x1, y1=y1, side=min(x1 - x0, y1 - y0)))
    return pd.DataFrame(rows)


def overlap(b, g):
    """Classes (other than the crop's own) whose boxes in the same image cover more than MAX_OVERLAP of the crop."""
    x0, y0, x1, y1 = int(b.x0), int(b.y0), int(b.x1), int(b.y1); out = []
    for c, h in g[g.cls != b.cls].groupby("cls"):
        m = np.zeros((y1 - y0, x1 - x0), bool)
        for r in h.itertuples():
            m[max(int(r.y0) - y0, 0):max(int(r.y1) - y0, 0), max(int(r.x0) - x0, 0):max(int(r.x1) - x0, 0)] = True
        if m.mean() > MAX_OVERLAP: out.append(c)
    return "|".join(out)


def crop_image(job):
    f, rs = job; im = Image.open(os.path.join(NUIM, f)).convert("RGB"); out = []
    for i, x0, y0, x1, y1 in rs:
        c = im.crop((int(x0), int(y0), int(x1), int(y1))); k = SIZE / max(c.size)
        c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.BILINEAR)
        q = Image.new("RGB", (SIZE, SIZE), (114, 114, 114)); q.paste(c, ((SIZE - c.width) // 2, (SIZE - c.height) // 2))
        out.append((i, np.asarray(q)))
    return out


if __name__ == "__main__":
    B = pd.concat([boxes("v1.0-train"), boxes("v1.0-val")], ignore_index=True)
    assert not set(B.log[B.subset == "train"]) & set(B.log[B.subset == "val"])          # no drive on both sides
    ok = B[B.side >= MIN_SIDE]
    n = ok.groupby(["cls", "subset"]).size().unstack(fill_value=0).reindex(CLASSES, fill_value=0)
    assert sorted(n.index[(n.train >= 1000) & (n.val >= 200)]) == sorted(HOLDOUT_OK), "HOLDOUT_OK does not match the counts"
    rng = np.random.default_rng(0)
    keep = np.sort(np.concatenate([rng.permutation(g.index.values)[:KEEP[s]] for (c, s), g in ok.groupby(["cls", "subset"])]))
    m = ok.loc[keep].copy()
    present = m.file.map(lambda f: os.path.exists(os.path.join(NUIM, f)))
    print(f"boxes {len(B)}, short side >= {MIN_SIDE}: {len(ok)}, kept {len(m)}, image missing {int((~present).sum())}")
    m = m[present]
    by_file = {f: g for f, g in B[B.file.isin(set(m.file))].groupby("file")}
    m["overlap"] = [overlap(b, by_file[b.file]) for b in m.itertuples()]
    m = m.reset_index(drop=True)
    X = np.empty((len(m), SIZE, SIZE, 3), np.uint8)
    jobs = [(f, [(r.Index, r.x0, r.y0, r.x1, r.y1) for r in g.itertuples()]) for f, g in m.groupby("file")]
    with Pool(48) as p:
        for out in p.imap_unordered(crop_image, jobs, chunksize=16):
            for i, a in out: X[i] = a
    os.makedirs(CROPS, exist_ok=True)
    np.save(os.path.join(CROPS, "X.npy"), X); m.to_csv(os.path.join(CROPS, "meta.csv"), index=False)
    t = pd.DataFrame(dict(all_train=B[B.subset == "train"].groupby("cls").size(), all_val=B[B.subset == "val"].groupby("cls").size(),
                          usable_train=n.train, usable_val=n.val, kept_train=m[m.subset == "train"].groupby("cls").size(),
                          kept_val=m[m.subset == "val"].groupby("cls").size())).reindex(CLASSES).fillna(0).astype(int)
    t["may_be_held_out"] = t.index.isin(HOLDOUT_OK)
    os.makedirs(os.path.join(EXP, "results"), exist_ok=True); t.to_csv(os.path.join(EXP, "results", "class_counts.csv"))
    print(t.to_string()); print("crops", X.shape)
