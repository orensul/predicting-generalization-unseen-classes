"""Train one encoder on the 18 seen classes of a nuImages split, then cache its penultimate features.

All runs: SGD with momentum 0.9, cosine learning-rate schedule, batch 128, random crop (padding 8) and horizontal
flip, mixed precision. The settings that vary between encoder versions are --epochs, --lr, --wd and --recipe:
  R1: cross-entropy.   R2: R1 + label smoothing 0.1 + per-batch mixup (alpha 0.2) or cutmix (alpha 1.0), 50/50.

  python train.py --split S1 --recipe R1 --epochs 20 --lr 0.1 --wd 5e-4 --seed 0
Writes ../runs/<name>/ (../runs_nuscenes/ with EXP3_DATASET=nuscenes) {train_log.json, features.npz}. No checkpoint is saved unless --save_model is given.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from nuim_common import ARCH, CROPS, RUNS, SIZE, head, memory_format, load_part, make_model, normalize, run_name, split_indices, tag

PAD = SIZE // 8
MF = memory_format(ARCH)          # set for the architecture in main()


def augment(x):
    B = x.size(0); dev = x.device
    xp = F.pad(x, (PAD, PAD, PAD, PAD))
    iy = torch.randint(0, 2 * PAD + 1, (B,), device=dev); ix = torch.randint(0, 2 * PAD + 1, (B,), device=dev)
    ar = torch.arange(SIZE, device=dev)
    rows = (iy[:, None] + ar)[:, :, None]; cols = (ix[:, None] + ar)[:, None, :]
    out = xp[torch.arange(B, device=dev)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def mix(x, y, rng):
    """Returns mixed x, partner labels, and weight of the original label."""
    perm = torch.randperm(x.size(0), device=x.device)
    if rng.random() < 0.5:                                    # mixup
        lam = float(rng.beta(0.2, 0.2))
        return lam * x + (1 - lam) * x[perm], y[perm], lam
    lam = float(rng.beta(1.0, 1.0))                           # cutmix
    r = np.sqrt(1 - lam); h = int(SIZE * r); w = int(SIZE * r)
    cy, cx = rng.integers(SIZE), rng.integers(SIZE)
    y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h // 2, SIZE), max(cx - w // 2, 0), min(cx + w // 2, SIZE)
    x = x.clone(); x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
    return x, y[perm], 1 - (y1 - y0) * (x1 - x0) / SIZE ** 2


@torch.no_grad()
def forward_all(net, x, bs=1000):
    """(features, logits) for all crops, no augmentation. Features = input of the last nn.Linear."""
    buf = []
    h = head(net)[1].register_forward_hook(lambda m, i, o: buf.append(i[0].float().cpu()))
    net.eval(); logits = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(net(normalize(x[i:i + bs]).contiguous(memory_format=MF)).float().cpu())
    h.remove()
    return torch.cat(buf).numpy(), torch.cat(logits).numpy()


def accuracies(logits, y):
    """Top-1 accuracy and balanced accuracy (mean recall over the classes present), in percent."""
    hit = logits.argmax(1) == y
    return float(hit.mean() * 100), float(np.mean([hit[y == c].mean() for c in np.unique(y)]) * 100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True); p.add_argument("--arch", default=ARCH)
    p.add_argument("--recipe", default="R1", choices=["R1", "R2"]); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20); p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4); p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--out_dir", default=RUNS); p.add_argument("--save_model", action="store_true")
    a = p.parse_args()
    global MF; MF = memory_format(a.arch)
    out = os.path.join(a.out_dir, run_name(a.split, a.arch, tag(a.recipe, a.epochs, a.lr, a.wd), a.seed)); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "features.npz")):
        print("[skip] done"); return
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
    X = np.load(os.path.join(CROPS, "X.npy"), mmap_mode="r"); parts = split_indices(a.split)
    xtr, ytr = load_part(X, *parts["seen_train"], dev); xte, yte = load_part(X, *parts["seen_test"], dev)
    n_cls = int(ytr.max()) + 1
    net = make_model(a.arch, n_cls).to(dev).to(memory_format=MF)
    opt = torch.optim.SGD(net.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd)
    steps = (len(xtr) + a.batch_size - 1) // a.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    ls = 0.1 if a.recipe == "R2" else 0.0
    hist = []; t0 = time.time()
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(xtr), device=dev); tot = 0.0
        for i in range(steps):
            idx = perm[i * a.batch_size:(i + 1) * a.batch_size]
            x, y = augment(normalize(xtr[idx])), ytr[idx]
            if a.recipe == "R2":
                x, y2, lam = mix(x, y, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x.contiguous(memory_format=MF))
                loss = F.cross_entropy(o, y, label_smoothing=ls)
                if a.recipe == "R2":
                    loss = lam * loss + (1 - lam) * F.cross_entropy(o, y2, label_smoothing=ls)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        if not np.isfinite(tot):
            raise RuntimeError("diverged")
        if ep % 10 == 9 or ep == a.epochs - 1:
            te = accuracies(forward_all(net, xte)[1], yte.cpu().numpy())[0]
            hist.append(dict(epoch=ep, train_loss=tot / steps, seen_test_acc=te))
            print(f"ep {ep:03d} loss {tot / steps:.4f} seen test {te:.2f} | {time.time() - t0:.0f}s", flush=True)

    _, l_tr = forward_all(net, xtr); f_te, l_te = forward_all(net, xte)
    acc_tr, bal_tr = accuracies(l_tr, ytr.cpu().numpy()); acc_te, bal_te = accuracies(l_te, yte.cpu().numpy())
    del xtr
    xu_tr, yu_tr = load_part(X, *parts["unseen_train"], dev); xu_te, yu_te = load_part(X, *parts["unseen_test"], dev)
    fu_tr, _ = forward_all(net, xu_tr); fu_te, _ = forward_all(net, xu_te)
    if a.save_model: torch.save(net.state_dict(), os.path.join(out, "final.pt"))
    json.dump(dict(params=vars(a), history=hist, seen_train_acc=acc_tr, seen_test_acc=acc_te, seen_train_bal_acc=bal_tr,
                   seen_test_bal_acc=bal_te, n_seen_train=len(ytr), n_seen_test=len(yte), wall_s=time.time() - t0),
              open(os.path.join(out, "train_log.json"), "w"), indent=1)
    np.savez(os.path.join(out, "features.npz"),                    # float16 to save disk; seen-train features are not kept
             seen_test=f_te.astype(np.float16), seen_test_y=yte.cpu().numpy(), seen_test_logits=l_te.astype(np.float16),
             unseen_train=fu_tr.astype(np.float16), unseen_train_y=yu_tr.cpu().numpy(),
             unseen_test=fu_te.astype(np.float16), unseen_test_y=yu_te.cpu().numpy())
    print(f"done: seen train {acc_tr:.2f} test {acc_te:.2f} (balanced {bal_te:.2f}) feat dim {f_te.shape[1]}", flush=True)


if __name__ == "__main__":
    main()
