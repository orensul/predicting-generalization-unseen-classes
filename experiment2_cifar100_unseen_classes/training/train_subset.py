"""Train one encoder on the seen classes of a CIFAR-100 split, then cache penultimate features.

R1: SGD(0.9) lr 0.1 cosine, wd 5e-4, random crop (pad 4) + flip, batch 128.
R2: R1 + label smoothing 0.1 + per-batch mixup (alpha 0.2) or cutmix (alpha 1.0), 50/50.
Data lives on the GPU and augmentation is done there (no dataloader workers).

  python train_subset.py --split S1 --arch ResNet18 --recipe R1 --seed 0
Writes ../runs/<name>/{final.pt, train_log.json, features.npz}.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from common import EXP, make_model, make_splits, load_subset, head, run_name


def augment(x):
    B = x.size(0); dev = x.device
    xp = F.pad(x, (4, 4, 4, 4))
    iy = torch.randint(0, 9, (B,), device=dev); ix = torch.randint(0, 9, (B,), device=dev)
    ar = torch.arange(32, device=dev)
    rows = (iy[:, None] + ar)[:, :, None]; cols = (ix[:, None] + ar)[:, None, :]
    out = xp[torch.arange(B, device=dev)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)   # (B,3,32,32)
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def mix(x, y, rng):
    """Returns mixed x, partner labels, and weight of the original label."""
    perm = torch.randperm(x.size(0), device=x.device)
    if rng.random() < 0.5:                                    # mixup
        lam = float(rng.beta(0.2, 0.2))
        return lam * x + (1 - lam) * x[perm], y[perm], lam
    lam = float(rng.beta(1.0, 1.0))                           # cutmix
    r = np.sqrt(1 - lam); h = int(32 * r); w = int(32 * r)
    cy, cx = rng.integers(32), rng.integers(32)
    y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h // 2, 32), max(cx - w // 2, 0), min(cx + w // 2, 32)
    x = x.clone(); x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
    return x, y[perm], 1 - (y1 - y0) * (x1 - x0) / 1024


@torch.no_grad()
def forward_all(net, x, bs=1000):
    """(features, logits) for all images, no augmentation. Features = input of the last nn.Linear."""
    buf = []
    h = head(net)[1].register_forward_hook(lambda m, i, o: buf.append(i[0].float().cpu()))
    net.eval(); logits = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(net(x[i:i + bs].contiguous(memory_format=torch.channels_last)).float().cpu())
    h.remove()
    return torch.cat(buf).numpy(), torch.cat(logits).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True); p.add_argument("--arch", required=True)
    p.add_argument("--recipe", default="R1", choices=["R1", "R2", "G"]); p.add_argument("--seed", type=int, default=0)
    # recipe G = grid run (matched-source-accuracy experiment): AdamW with the given lr / wd, plain cross-entropy, no checkpoint saved
    p.add_argument("--lr", type=float, default=0.1); p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--out_dir", default=os.path.join(EXP, "runs"))
    a = p.parse_args()
    tag = f"G-lr{a.lr:g}-wd{a.wd:g}" if a.recipe == "G" else a.recipe
    out = os.path.join(a.out_dir, run_name(a.split, a.arch, tag, a.seed)); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "features.npz")):
        print("[skip] done"); return
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
    sp = make_splits()[a.split]; seen, unseen = sp["seen"], sp["unseen"]
    xtr, ytr = load_subset(True, seen, dev); xte, yte = load_subset(False, seen, dev)
    net = make_model(a.arch, len(seen)).to(dev).to(memory_format=torch.channels_last)
    opt = (torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd) if a.recipe == "G"
           else torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4))
    steps = (len(xtr) + a.batch_size - 1) // a.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    ls = 0.1 if a.recipe == "R2" else 0.0
    hist = []; t0 = time.time()
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(xtr), device=dev); tot = 0.0
        for i in range(steps):
            idx = perm[i * a.batch_size:(i + 1) * a.batch_size]
            x, y = augment(xtr[idx]), ytr[idx]
            if a.recipe == "R2":
                x, y2, lam = mix(x, y, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x.contiguous(memory_format=torch.channels_last))
                loss = F.cross_entropy(o, y, label_smoothing=ls)
                if a.recipe == "R2":
                    loss = lam * loss + (1 - lam) * F.cross_entropy(o, y2, label_smoothing=ls)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        if not np.isfinite(tot):
            raise RuntimeError("diverged")
        if ep % 10 == 9 or ep == a.epochs - 1:
            te = float((torch.tensor(forward_all(net, xte)[1]).argmax(1) == yte.cpu()).float().mean()) * 100
            hist.append(dict(epoch=ep, train_loss=tot / steps, seen_test_acc=te))
            print(f"ep {ep:03d} loss {tot / steps:.4f} seen test {te:.2f} | {time.time() - t0:.0f}s", flush=True)

    f_tr, l_tr = forward_all(net, xtr); f_te, l_te = forward_all(net, xte)
    acc_tr = float((l_tr.argmax(1) == ytr.cpu().numpy()).mean() * 100); acc_te = float((l_te.argmax(1) == yte.cpu().numpy()).mean() * 100)
    xu_tr, yu_tr = load_subset(True, unseen, dev); xu_te, yu_te = load_subset(False, unseen, dev)
    fu_tr, _ = forward_all(net, xu_tr); fu_te, _ = forward_all(net, xu_te)
    if a.recipe != "G": torch.save(net.state_dict(), os.path.join(out, "final.pt"))
    json.dump(dict(params=vars(a), history=hist, seen_train_acc=acc_tr, seen_test_acc=acc_te, wall_s=time.time() - t0),
              open(os.path.join(out, "train_log.json"), "w"), indent=1)
    np.savez(os.path.join(out, "features.npz"),
             seen_train=f_tr, seen_train_y=ytr.cpu().numpy(), seen_test=f_te, seen_test_y=yte.cpu().numpy(),
             seen_test_logits=l_te, unseen_train=fu_tr, unseen_train_y=yu_tr.cpu().numpy(),
             unseen_test=fu_te, unseen_test_y=yu_te.cpu().numpy())
    print(f"done: seen train {acc_tr:.2f} test {acc_te:.2f} feat dim {f_te.shape[1]}", flush=True)


if __name__ == "__main__":
    main()
