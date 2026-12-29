"""Shared pieces for experiment 2: class splits, CIFAR-100 arrays on GPU, model with a new head."""
import json, os, sys
import numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))      # .../training
EXP = os.path.dirname(HERE)                             # experiment directory: runs/, results/, logs/ live here
ROOT = os.path.dirname(EXP)                             # repository root: data/, external/

MEAN = (0.5071, 0.4865, 0.4409); STD = (0.2673, 0.2564, 0.2762)   # CIFAR-100
ARCHS = ["ResNet18", "ResNet50", "VGG13", "VGG19", "MobileNet", "DenseNet121"]
# Size groups: unmodified standard architectures with a similar number of backbone parameters (in millions).
# Selection inside a group compares encoders of similar capacity (analysis/analyze_size_groups.py).
SIZE_GROUPS = {
    "3M":  {"MobileNet": 3.21, "EfficientNetB0": 3.60},
    "10M": {"VGG11": 9.23, "VGG13": 9.41, "ResNet18": 11.17, "DenseNet169": 12.48},
    "20M": {"DenseNet201": 18.09, "VGG19": 20.04, "ResNet34": 21.28, "ResNet50": 23.50},
}
EXTRA_ARCHS = [a for g in SIZE_GROUPS.values() for a in g if a not in ARCHS]     # trained in addition to ARCHS
RECIPES = ["R1", "R2"]; SEEDS = [0, 1, 2]; SPLITS = ["S1", "S2", "S3"]


def fine_to_coarse():
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(ROOT, "data/hf_raw/c100_train.parquet"), columns=["fine_label", "coarse_label"])
    f, c = np.asarray(t.column(0).to_pylist()), np.asarray(t.column(1).to_pylist())
    m = np.full(100, -1)
    m[f] = c
    assert (m >= 0).all() and all(len(set(c[f == k])) == 1 for k in range(100))
    return m


def make_splits(path=os.path.join(HERE, "splits.json")):
    """S1/S2: 50 random seen classes (seeds 0/1). S3: 10 random superclasses seen (seed 0), other 10 unseen."""
    if os.path.exists(path):
        return json.load(open(path))
    f2c = fine_to_coarse(); out = {}
    for name, seed in [("S1", 0), ("S2", 1)]:
        seen = sorted(np.random.default_rng(seed).permutation(100)[:50].tolist())
        out[name] = dict(seen=seen, unseen=sorted(set(range(100)) - set(seen)))
    sc = sorted(np.random.default_rng(0).permutation(20)[:10].tolist())
    seen = [k for k in range(100) if f2c[k] in sc]
    out["S3"] = dict(seen=seen, unseen=[k for k in range(100) if f2c[k] not in sc], seen_superclasses=sc)
    out["fine_to_coarse"] = f2c.tolist()
    json.dump(out, open(path, "w"))
    return out


def load_subset(train, classes, device):
    """Images of the given classes as a normalized float tensor on `device`; labels remapped to 0..len-1."""
    d = np.load(os.path.join(ROOT, "data", f"cifar100_{'train' if train else 'test'}.npz"))
    remap = np.full(100, -1); remap[classes] = np.arange(len(classes))
    keep = remap[d["labels"]] >= 0
    x = torch.tensor(d["images"][keep], device=device).permute(0, 3, 1, 2).float().div_(255)
    x = (x - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return x, torch.tensor(remap[d["labels"][keep]], device=device)


def head(model):
    name, lin = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    return name, lin


def make_model(arch, n_classes):
    # CIFAR model definitions of the Chou et al. repository (cloned by setup_external.sh); imported here so that
    # the probing and analysis scripts, which only need the paths and splits above, work without it
    sys.path.insert(0, os.path.join(ROOT, "external", "ood-generalization-geometry"))
    from models import build_model, densenet
    # DenseNet169 / DenseNet201 are defined in the repository but not listed in its build_model
    m = getattr(densenet, arch)("cifar") if arch in ("DenseNet169", "DenseNet201") else build_model(arch, dataset="cifar")
    name, lin = head(m)
    assert "." not in name
    setattr(m, name, nn.Linear(lin.in_features, n_classes))
    return m


def run_name(split, arch, recipe, seed):
    return f"{split}_{arch}_{recipe}_s{seed}"
