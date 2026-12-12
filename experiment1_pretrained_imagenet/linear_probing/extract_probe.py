"""
Pretrained-model experiment (Chou et al., ICLR 2026, Sec. 4): for one torchvision architecture and
one weight version, extract frozen penultimate features on each downstream dataset and train linear
probes. Writes ../results/<arch>__<version>.json.

Protocol (App. A.1, D.3): input to the final linear layer; images resized to SxS (bicubic, S = the
weights' crop size: 224 for CNNs, 384 for ViT-B/16 SWAG-E2E) and normalized with ImageNet stats; no
augmentation. Probes:
  paper : raw features, Adam lr 0.1, cross-entropy, 50 epochs, batch 256, mean over 3 seeds
  std   : standardized features, Adam lr 1e-3, 50 epochs, cosine schedule, batch 256, seed 0
          (the probe of experiment 2, as a robustness check)

  python extract_probe.py --arch resnet50 --version V1 --gpu 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as M
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt_data import DATASETS, ImageList, load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SWAG = {"V1": "IMAGENET1K_SWAG_LINEAR_V1", "V2": "IMAGENET1K_SWAG_E2E_V1"}


def get_weights(arch, version):
    W = M.get_model_weights(arch)
    names = [w.name for w in W]
    key = f"IMAGENET1K_{version}" if f"IMAGENET1K_{version}" in names else SWAG[version]
    return W[key]


def build(arch, version, device):
    w = get_weights(arch, version)
    model = M.get_model(arch, weights=w).eval().to(device)
    size = w.transforms().crop_size[0]
    return model, w, size


def last_linear(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)][-1]


@torch.no_grad()
def extract(model, ds, device, workers, bs=256):
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                                         pin_memory=True, persistent_workers=False)
    buf = []
    h = last_linear(model).register_forward_hook(lambda m, i, o: buf.append(i[0].float().cpu()))
    for x, _ in loader:
        model(x.to(device, non_blocking=True))
    h.remove()
    return torch.cat(buf).numpy()


def probe(Xtr, ytr, Xte, yte, device, lr, epochs=50, bs=256, seed=0, standardize=False, cosine=False):
    torch.manual_seed(seed)
    if standardize:
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    A = torch.tensor(Xtr, dtype=torch.float32, device=device)
    B = torch.tensor(Xte, dtype=torch.float32, device=device)
    ya = torch.tensor(ytr, device=device); yb = torch.tensor(yte, device=device)
    clf = nn.Linear(A.shape[1], int(max(ytr.max(), yte.max())) + 1).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
    for _ in range(epochs):
        perm = torch.randperm(len(A), device=device)
        for i in range(0, len(A), bs):
            idx = perm[i:i + bs]
            loss = nn.functional.cross_entropy(clf(A[idx]), ya[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if sched: sched.step()
    with torch.no_grad():
        return 100.0 * (clf(B).argmax(1) == yb).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True)
    p.add_argument("--version", choices=["V1", "V2"], required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=11)
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f"{a.arch}__{a.version}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    device = torch.device(f"cuda:{a.gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model, w, size = build(a.arch, a.version, device)
    res.update({"arch": a.arch, "version": a.version, "weights": w.name, "input_size": size,
                "imagenet_top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"],
                "feature_dim": last_linear(model).in_features})
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize(IMNET_MEAN, IMNET_STD)])
    res.setdefault("probe", {})
    for name in a.datasets:
        if name in res["probe"]:
            continue
        t0 = time.time()
        d = load(name)
        Xtr = extract(model, ImageList(*d["train"], tf), device, a.workers)
        Xte = extract(model, ImageList(*d["test"], tf), device, a.workers)
        ytr, yte = d["train"][1], d["test"][1]
        paper = [probe(Xtr, ytr, Xte, yte, device, lr=0.1, seed=s) for s in range(3)]
        std = probe(Xtr, ytr, Xte, yte, device, lr=1e-3, standardize=True, cosine=True)
        res["probe"][name] = {"paper_mean": float(np.mean(paper)), "paper_seeds": paper, "std": std,
                              "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_classes": int(len(np.unique(ytr)))}
        json.dump(res, open(out_path, "w"), indent=1)
        print(f"{a.arch} {a.version} {name}: paper {np.mean(paper):.2f} (+-{np.std(paper):.2f})  std {std:.2f}  "
              f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
