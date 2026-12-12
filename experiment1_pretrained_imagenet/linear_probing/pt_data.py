"""
Downstream datasets for the pretrained-model experiment (Chou et al., ICLR 2026, Sec. 4 / App. A.1, D).
Official splits; probe is trained on `train` and evaluated on `test`.

  flowers102     train+validation (2040) / test (6149)
  stanford_cars  train (8144) / test (8041)
  oxford_pets    trainval (3680) / test (3669)
  food101        train (75750) / validation = official test (25250)
  dtd            split 1: train+validation (3760) / test (1880)
  fgvc_aircraft  trainval (6667) / test (3333), 100 variants (torchvision)
  ham10000       the HF mirror's splits overlap (3,339 images in >1 split), so we re-split the
                 10,015 unique images 80/20 grouped by lesion_id (seed 0)
"""
import glob
import io
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import Dataset

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "pretrained")   # <repo>/data/pretrained
DATASETS = ["flowers102", "stanford_cars", "oxford_pets", "food101", "dtd", "fgvc_aircraft", "ham10000"]
SPLITS = {"flowers102": (["train", "validation"], ["test"]), "stanford_cars": (["train"], ["test"]),
          "oxford_pets": (["train"], ["test"]), "food101": (["train"], ["validation"]),
          "dtd": (["train", "validation"], ["test"])}


def _read(name, prefixes, cols=("image", "label")):
    tabs = []
    for p in prefixes:
        for f in sorted(glob.glob(os.path.join(ROOT, name, "data", f"{p}-*.parquet"))):
            tabs.append(pq.read_table(f, columns=list(cols)).to_pandas())
    import pandas as pd
    return pd.concat(tabs, ignore_index=True)


def load(name):
    """Return dict split -> (list of image sources, int labels). A source is JPEG/PNG bytes or a file path."""
    if name in SPLITS:
        out = {}
        for split, prefixes in zip(["train", "test"], SPLITS[name]):
            d = _read(name, prefixes)
            out[split] = ([im["bytes"] for im in d["image"]], d["label"].to_numpy().astype(np.int64))
        return out
    if name == "ham10000":
        d = _read(name, ["train", "validation", "test"], cols=("image", "image_id", "lesion_id", "dx"))
        d = d.drop_duplicates("image_id").reset_index(drop=True)
        classes = sorted(d.dx.unique())
        y = d.dx.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(np.int64)
        lesions = np.array(sorted(d.lesion_id.unique()))
        rng = np.random.default_rng(0)
        test_lesions = set(rng.choice(lesions, int(round(0.2 * len(lesions))), replace=False))
        te = d.lesion_id.isin(test_lesions).to_numpy()
        imgs = [im["bytes"] for im in d["image"]]
        return {"train": ([imgs[i] for i in np.where(~te)[0]], y[~te]),
                "test": ([imgs[i] for i in np.where(te)[0]], y[te])}
    if name == "fgvc_aircraft":
        import torchvision
        out = {}
        for split, tv in [("train", "trainval"), ("test", "test")]:
            ds = torchvision.datasets.FGVCAircraft(os.path.join(ROOT, name), split=tv, annotation_level="variant",
                                                   download=False)
            out[split] = (list(ds._image_files), np.asarray(ds._labels, dtype=np.int64))
        return out
    raise ValueError(name)


class ImageList(Dataset):
    def __init__(self, sources, labels, transform):
        self.sources, self.labels, self.transform = sources, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        s = self.sources[i]
        img = Image.open(io.BytesIO(s) if isinstance(s, (bytes, bytearray)) else s).convert("RGB")
        return self.transform(img), int(self.labels[i])
