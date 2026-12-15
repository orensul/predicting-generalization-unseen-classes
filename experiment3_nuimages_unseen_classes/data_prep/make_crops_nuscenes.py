"""Object crops of nuScenes for experiment 3 (the nuScenes repeat of the nuImages experiment).

nuScenes labels objects with 3D boxes. Each 3D box of a keyframe is projected into the six camera images; the 2D box
is the rectangle around the projected corners that lie in front of the camera, clipped to the image.
Reads NUSCENES_ROOT (default ~/nuscenes: v1.0-trainval/ and samples/CAM_*/) and writes
  ../../data/nuscenes_crops/X.npy, meta.csv      same format as make_crops.py
  ../results_nuscenes/class_counts.csv
A projected box is used if
  - the annotation's visibility label is 60-80% or 80-100% (the object is mostly unoccluded),
  - the centre of the 3D box is in front of the camera and at least half of the projected rectangle is inside the image,
  - the short side of the clipped rectangle is at least 40 pixels.
The same physical object is annotated in up to 40 consecutive keyframes, so at most 10 crops per object instance are kept
(random, seed 0); then at most 14,000 train and 2,500 val crops per class.
Train / val: nuScenes drives (logs) are split 80 / 20 at random (seed 0), so no drive is on both sides.
`overlap` lists the other classes whose projected boxes (any visibility or size) cover more than 5% of the crop.

  python make_crops_nuscenes.py [--count_only]
"""
import argparse, collections, json, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
os.environ["EXP3_DATASET"] = "nuscenes"
from nuim_common import CLASSES, CROPS, MAX_OVERLAP, MIN_SIDE, NUSC, RESULTS, SIZE, make_splits  # noqa: E402

KEEP = dict(train=14000, val=2500); PER_INSTANCE = 10; VISIBLE = {"3", "4"}; W, H = 1600, 900
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

SIGNS = np.array([[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], float) / 2


def project_all():
    L = lambda n: json.load(open(os.path.join(NUSC, "v1.0-trainval", n + ".json")))
    cat = {c["token"]: c["name"] for c in L("category")}; inst = {i["token"]: cat[i["category_token"]] for i in L("instance")}
    sensor = {s["token"]: s["channel"] for s in L("sensor")}
    cs = {c["token"]: c for c in L("calibrated_sensor")}; ego = {e["token"]: e for e in L("ego_pose")}
    scene = {s["token"]: s for s in L("scene")}; log = {l["token"]: l for l in L("log")}
    sample_log = {s["token"]: log[scene[s["scene_token"]]["log_token"]] for s in L("sample")}
    anns = collections.defaultdict(list)
    for a in L("sample_annotation"):
        if inst[a["instance_token"]] in CLASSES: anns[a["sample_token"]].append(a)
    rows = []
    for d in L("sample_data"):
        if not d["is_key_frame"] or sensor[cs[d["calibrated_sensor_token"]]["sensor_token"]] not in CAMS: continue
        A = anns.get(d["sample_token"])
        if not A: continue
        c, e = cs[d["calibrated_sensor_token"]], ego[d["ego_pose_token"]]
        Re, te, Rc, tc, K = rot(e["rotation"]), np.array(e["translation"]), rot(c["rotation"]), np.array(c["translation"]), np.array(c["camera_intrinsic"])
        l = sample_log[d["sample_token"]]
        for a in A:
            wd, ln, ht = a["size"]
            corners = (SIGNS * [ln, wd, ht]) @ rot(a["rotation"]).T + a["translation"]             # global frame
            pts = np.vstack([corners, a["translation"]])
            pts = ((pts - te) @ Re - tc) @ Rc                                                      # ego frame, then camera frame
            if pts[8, 2] <= 0.5: continue                                                          # centre behind the camera
            front = pts[:8][pts[:8, 2] > 0.1]
            if len(front) < 4: continue
            uv = front @ K.T; uv = uv[:, :2] / uv[:, 2:3]
            x0, y0, x1, y1 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if cx1 - cx0 < 1 or cy1 - cy0 < 1: continue
            inside = (cx1 - cx0) * (cy1 - cy0) / max((x1 - x0) * (y1 - y0), 1e-9)
            rows.append((a["token"], a["instance_token"], inst[a["instance_token"]], l["logfile"], l["location"], d["filename"],
                         round(cx0), round(cy0), round(cx1), round(cy1), a["visibility_token"], inside))
    B = pd.DataFrame(rows, columns=["ann", "instance", "cls", "log", "location", "file", "x0", "y0", "x1", "y1", "visibility", "inside"])
    B["side"] = np.minimum(B.x1 - B.x0, B.y1 - B.y0)
    logs = sorted(B.log.unique()); val = set(np.random.default_rng(0).permutation(logs)[:round(0.2 * len(logs))])
    B["subset"] = np.where(B.log.isin(val), "val", "train")
    return B


def crop_image(job):
    f, rs, others = job; im = Image.open(os.path.join(NUSC, f)).convert("RGB"); out = []
    for i, cls, x0, y0, x1, y1 in rs:
        cov = {}
        for c, a0, b0, a1, b1 in others:
            if c == cls: continue
            m = cov.setdefault(c, np.zeros((y1 - y0, x1 - x0), bool))
            m[max(b0 - y0, 0):max(b1 - y0, 0), max(a0 - x0, 0):max(a1 - x0, 0)] = True
        ov = "|".join(sorted(c for c, m in cov.items() if m.mean() > MAX_OVERLAP))
        c = im.crop((x0, y0, x1, y1)); k = SIZE / max(c.size)
        c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.BILINEAR)
        q = Image.new("RGB", (SIZE, SIZE), (114, 114, 114)); q.paste(c, ((SIZE - c.width) // 2, (SIZE - c.height) // 2))
        out.append((i, np.asarray(q), ov))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--count_only", action="store_true"); a = ap.parse_args()
    B = project_all()
    ok = B[B.visibility.isin(VISIBLE) & (B.inside >= 0.5) & (B.side >= MIN_SIDE)]
    rng = np.random.default_rng(0)
    one = ok.loc[np.sort(np.concatenate([rng.permutation(g.index.values)[:PER_INSTANCE] for _, g in ok.groupby("instance")]))]
    keep = np.sort(np.concatenate([rng.permutation(g.index.values)[:KEEP[s]] for (c, s), g in one.groupby(["cls", "subset"])]))
    m = one.loc[keep].copy()
    cnt = lambda d, s: d[d.subset == s].groupby("cls").size()
    t = pd.DataFrame(dict(projected_train=cnt(B, "train"), projected_val=cnt(B, "val"), usable_train=cnt(ok, "train"), usable_val=cnt(ok, "val"),
                          instances_train=ok[ok.subset == "train"].groupby("cls").instance.nunique(), instances_val=ok[ok.subset == "val"].groupby("cls").instance.nunique(),
                          kept_train=cnt(m, "train"), kept_val=cnt(m, "val"))).reindex(CLASSES).fillna(0).astype(int)
    held = {c for s in make_splits().values() for c in s["unseen"]}; t["held_out_in_a_split"] = t.index.isin(held)
    print(f"projected boxes {len(B)}, usable {len(ok)}, after {PER_INSTANCE} per instance {len(one)}, kept {len(m)}; "
          f"drives train/val {B[B.subset == 'train'].log.nunique()}/{B[B.subset == 'val'].log.nunique()}")
    print(t.to_string())
    os.makedirs(RESULTS, exist_ok=True); t.to_csv(os.path.join(RESULTS, "class_counts.csv"))
    if a.count_only: sys.exit()
    present = m.file.map(lambda f: os.path.exists(os.path.join(NUSC, f))); print("image missing", int((~present).sum())); m = m[present].reset_index(drop=True)
    others = {f: [(r.cls, r.x0, r.y0, r.x1, r.y1) for r in g.itertuples()] for f, g in B[B.file.isin(set(m.file))].groupby("file")}
    jobs = [(f, [(r.Index, r.cls, r.x0, r.y0, r.x1, r.y1) for r in g.itertuples()], others[f]) for f, g in m.groupby("file")]
    X = np.empty((len(m), SIZE, SIZE, 3), np.uint8); ov = [""] * len(m)
    with Pool(48) as p:
        for out in p.imap_unordered(crop_image, jobs, chunksize=16):
            for i, arr, o in out: X[i] = arr; ov[i] = o
    m["overlap"] = ov
    os.makedirs(CROPS, exist_ok=True); np.save(os.path.join(CROPS, "X.npy"), X)
    m[["ann", "cls", "subset", "log", "location", "file", "x0", "y0", "x1", "y1", "side", "overlap", "instance", "visibility"]].to_csv(os.path.join(CROPS, "meta.csv"), index=False)
    print("crops", X.shape)
