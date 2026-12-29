"""Shared pieces for experiment 3: nuImages classes, class splits, crops on the GPU, model with a new head."""
import itertools, json, os, sys
import numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))      # .../training
EXP = os.path.dirname(HERE)                             # experiment directory: runs/, results/, logs/ live here
ROOT = os.path.dirname(EXP)                             # repository root: data/, external/
NUIM = os.environ.get("NUIMAGES_ROOT", os.path.expanduser("~/nuimages"))     # v1.0-train/, v1.0-val/, samples/
# The experiment runs on nuImages (default) or, with EXP3_DATASET=nuscenes, on nuScenes. Each dataset has its own
# crops, runs, results and logs; classes, class splits, settings and code are the same.
DATASET = os.environ.get("EXP3_DATASET", "nuimages"); assert DATASET in ("nuimages", "nuscenes")
SFX = "" if DATASET == "nuimages" else "_" + DATASET
CROPS = os.path.join(ROOT, "data", DATASET + "_crops")  # written by data_prep/make_crops.py / make_crops_nuscenes.py
RUNS, RESULTS, LOGS = os.path.join(EXP, "runs" + SFX), os.path.join(EXP, "results" + SFX), os.path.join(EXP, "logs" + SFX)
NUSC = os.environ.get("NUSCENES_ROOT", os.path.expanduser("~/nuscenes"))     # v1.0-trainval/, samples/CAM_*/

SIZE = 64                                               # crops are letterboxed to SIZE x SIZE
MIN_SIDE = 40                                           # boxes with a shorter side (pixels) are not used
MAX_OVERLAP = 0.05                                      # a seen-class crop is dropped if an unseen class covers more of it
MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)

# The 23 object classes of nuImages / nuScenes (vehicle.ego and the surface classes are not objects).
CLASSES = ["animal", "human.pedestrian.adult", "human.pedestrian.child", "human.pedestrian.construction_worker",
           "human.pedestrian.personal_mobility", "human.pedestrian.police_officer", "human.pedestrian.stroller",
           "human.pedestrian.wheelchair", "movable_object.barrier", "movable_object.debris",
           "movable_object.pushable_pullable", "movable_object.trafficcone", "static_object.bicycle_rack",
           "vehicle.bicycle", "vehicle.bus.bendy", "vehicle.bus.rigid", "vehicle.car", "vehicle.construction",
           "vehicle.emergency.ambulance", "vehicle.emergency.police", "vehicle.motorcycle", "vehicle.trailer", "vehicle.truck"]
# Classes that may be held out: at least 1,000 usable boxes in the train images and 200 in the val images, so that a
# linear probe on them is reliable. The other 8 classes (23 to 322 train boxes) are always among the seen classes.
HOLDOUT_OK = ["human.pedestrian.adult", "human.pedestrian.construction_worker", "human.pedestrian.personal_mobility",
              "movable_object.barrier", "movable_object.debris", "movable_object.pushable_pullable",
              "movable_object.trafficcone", "static_object.bicycle_rack", "vehicle.bicycle", "vehicle.bus.rigid",
              "vehicle.car", "vehicle.construction", "vehicle.motorcycle", "vehicle.trailer", "vehicle.truck"]
NEW_TYPE = ["movable_object.barrier", "movable_object.debris", "movable_object.pushable_pullable",
            "movable_object.trafficcone", "static_object.bicycle_rack"]     # every class that is neither vehicle nor human

# caps (crops per class), applied with a fixed seed after the overlap filter
CAP = dict(seen_train=10000, seen_test=2000, unseen_train=1000, unseen_test=500)

# Encoder versions: 24 training settings (3 training lengths x 2 learning rates x 2 weight decays x 2 recipes)
# for each of eight architectures. Versions are compared inside an architecture.
ARCHS = ["ResNet18", "VGG16", "ViT-S", "ResNet50", "DenseNet121", "MobileNetV2", "ResNet34", "MobileNetV3L"]; ARCH = ARCHS[0]
EPOCHS = [5, 20, 60]; LRS = [0.1, 0.01]; WDS = [5e-4, 0.0]; RECIPES = ["R1", "R2"]; SEEDS = [0, 1, 2]; SPLITS = ["S1", "S2", "S3"]


def tag(recipe, epochs, lr, wd):
    return f"{recipe}-e{epochs}-lr{lr:g}-wd{wd:g}"

CONFIGS = [dict(recipe=r, epochs=e, lr=l, wd=w, tag=tag(r, e, l, w)) for r, e, l, w in itertools.product(RECIPES, EPOCHS, LRS, WDS)]


def run_name(split, arch, tag, seed):
    return f"{split}_{arch}_{tag}_s{seed}"


# Two more 'new type' splits, each holding out one whole group of classes, as S3 does for the movable / static objects.
# Every class of the group is removed from training; the probe uses the group's classes of HOLDOUT_OK.
GROUP_SPLITS = dict(S4="vehicle", S5="human")           # S4: no vehicle is seen (7-way probe); S5: no human is seen (3-way probe)


def make_splits(path=os.path.join(HERE, "splits.json")):
    """S1 / S2: 5 random classes of HOLDOUT_OK are unseen (seeds 0 / 1), the other 18 seen.
    S3: the 5 'new type' classes (no vehicle and no human is held out; no movable or static object is seen).
    S4 / S5: a whole group (GROUP_SPLITS) is held out. 'unseen' are its classes with enough crops for a probe;
    'excluded' are its other classes, which are neither trained on nor probed."""
    if os.path.exists(path):
        return json.load(open(path))
    out = {}
    for name, seed in [("S1", 0), ("S2", 1)]:
        un = sorted(np.random.default_rng(seed).permutation(HOLDOUT_OK)[:5].tolist())
        out[name] = dict(unseen=un, seen=[c for c in CLASSES if c not in un])
    out["S3"] = dict(unseen=NEW_TYPE, seen=[c for c in CLASSES if c not in NEW_TYPE])
    for name, group in GROUP_SPLITS.items():
        held = [c for c in CLASSES if c.split(".")[0] == group]
        out[name] = dict(unseen=[c for c in held if c in HOLDOUT_OK], excluded=[c for c in held if c not in HOLDOUT_OK],
                         seen=[c for c in CLASSES if c not in held])
    json.dump(out, open(path, "w"), indent=1)
    return out


def split_indices(split):
    """Row indices into the crop array for the four parts of a split, and the labels (position in seen / unseen list)."""
    import pandas as pd
    sp = make_splits()[split]
    m = pd.read_csv(os.path.join(CROPS, "meta.csv"), keep_default_na=False)
    is_un = m.cls.isin(sp["unseen"]).values
    # seen-class crops that show a held-out object are removed (overlap column: classes covering > MAX_OVERLAP)
    hidden = set(sp["unseen"]) | set(sp.get("excluded", []))
    leak = np.array([any(c in hidden for c in o.split("|")) if o else False for o in m.overlap])
    rng = np.random.default_rng(0); out = {}
    for part, sel, names in [("seen_train", ~is_un & ~leak & (m.subset == "train").values, sp["seen"]),
                             ("seen_test", ~is_un & ~leak & (m.subset == "val").values, sp["seen"]),
                             ("unseen_train", is_un & (m.subset == "train").values, sp["unseen"]),
                             ("unseen_test", is_un & (m.subset == "val").values, sp["unseen"])]:
        idx = []
        for c in names:
            i = np.flatnonzero(sel & (m.cls == c).values)
            idx.append(np.sort(rng.permutation(i)[:CAP[part]]))
        idx = np.concatenate(idx)
        out[part] = (idx, m.cls.iloc[idx].map({c: k for k, c in enumerate(names)}).values)
    return out


def load_part(X, idx, y, device):
    """uint8 crops (n, SIZE, SIZE, 3) on the GPU as (n, 3, SIZE, SIZE); normalize() is applied per batch."""
    return torch.tensor(X[idx], device=device).permute(0, 3, 1, 2).contiguous(), torch.tensor(y, device=device)


def normalize(x):
    x = x.float().div_(255)
    return (x - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)


def memory_format(arch):
    """channels_last is faster, but the VGG definition flattens its feature map with .view(), which needs the default layout."""
    return torch.contiguous_format if arch.startswith("VGG") else torch.channels_last


def head(model):
    name, lin = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    return name, lin


def make_model(arch, n_classes):
    if arch == "ViT-S":
        # The torchvision VisionTransformer class, unmodified, with the ViT-S configuration (12 layers, 6 heads,
        # width 384, MLP 1536) and 8-pixel patches: 64 patches + class token for a 64-pixel crop. The Chou et al.
        # repository has no transformer. Its feature is the class token after the final layer norm (384-d).
        from torchvision.models.vision_transformer import VisionTransformer
        return VisionTransformer(image_size=SIZE, patch_size=8, num_layers=12, num_heads=6, hidden_dim=384, mlp_dim=1536,
                                 num_classes=n_classes)
    if arch in ("DenseNet121", "MobileNetV2", "MobileNetV3L"):
        # Unmodified torchvision models (ImageNet form, random weights): the definitions in the Chou et al. repository do
        # not accept 64-pixel crops. Features: 1024-d (DenseNet121) and 1280-d (both MobileNets), the input of the last linear layer.
        import torchvision.models as tv
        return getattr(tv, {"DenseNet121": "densenet121", "MobileNetV2": "mobilenet_v2",
                            "MobileNetV3L": "mobilenet_v3_large"}[arch])(num_classes=n_classes)
    # Unmodified model definitions of the Chou et al. repository (cloned by setup_external.sh), in their 64-pixel
    # ("tinyimagenet") form. ResNet18: 7x7 stride-2 first convolution and max pooling, as in the ImageNet ResNet.
    # VGG16: the 13 convolution layers with batch normalisation; its feature is the flattened 2x2x512 map (2048-d).
    sys.path.insert(0, os.path.join(ROOT, "external", "ood-generalization-geometry"))
    from models import build_model
    m = build_model(arch, dataset="tinyimagenet")
    name, lin = head(m)
    assert "." not in name
    setattr(m, name, nn.Linear(lin.in_features, n_classes))
    return m
