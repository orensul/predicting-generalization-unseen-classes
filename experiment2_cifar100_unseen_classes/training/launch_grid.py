"""Matched-source-accuracy experiment: ResNet18, AdamW, the paper's lr x wd grid, 3 seeds, 3 class splits, 200 epochs.
3 concurrent jobs per GPU. Features go to ../runs_grid/."""
import itertools, os, queue, subprocess, sys, threading
from common import HERE, EXP, run_name
LRS = [0.0015625, 0.00625, 0.025, 0.1]; WDS = [0.0, 0.0025, 0.005, 0.01]
q = queue.Queue()
for sp, lr, wd, s in itertools.product(sys.argv[1:] or ["S1", "S2", "S3"], LRS, WDS, [0, 1, 2]):
    n = run_name(sp, "ResNet18", f"G-lr{lr:g}-wd{wd:g}", s)
    if not os.path.exists(f"{EXP}/runs_grid/{n}/features.npz"): q.put((sp, lr, wd, s, n))
print(q.qsize(), "jobs", flush=True); os.makedirs(f"{EXP}/logs_grid", exist_ok=True)
def worker(gpu):
    while True:
        try: sp, lr, wd, s, n = q.get_nowait()
        except queue.Empty: return
        rc = subprocess.call([sys.executable, "train_subset.py", "--split", sp, "--arch", "ResNet18", "--recipe", "G", "--lr", str(lr), "--wd", str(wd),
                              "--seed", str(s), "--epochs", "200", "--out_dir", f"{EXP}/runs_grid"], cwd=HERE,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=open(f"{EXP}/logs_grid/{n}.log", "w"), stderr=subprocess.STDOUT)
        print(("ok  " if rc == 0 else "FAIL") + " " + n, flush=True)
ts = [threading.Thread(target=worker, args=(g,)) for g in range(8) for _ in range(3)]
[t.start() for t in ts]; [t.join() for t in ts]
print("ALL DONE", flush=True)
