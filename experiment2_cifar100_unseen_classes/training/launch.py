"""Run all training jobs: 2 concurrent jobs per GPU, split S1 first, slow architectures first within a split."""
import itertools, os, queue, subprocess, sys, threading
from common import ARCHS, RECIPES, SEEDS, SPLITS, HERE, EXP, run_name
SLOW = ["DenseNet121", "MobileNet", "ResNet50", "VGG19", "ResNet18", "VGG13"]
splits = sys.argv[1:] or SPLITS
q = queue.Queue()
for sp in splits:
    for a, r, s in itertools.product(SLOW, RECIPES, SEEDS):
        if not os.path.exists(f"{EXP}/runs/{run_name(sp, a, r, s)}/features.npz"): q.put((sp, a, r, s))
print(q.qsize(), "jobs", flush=True); os.makedirs(f"{EXP}/logs", exist_ok=True)
def worker(gpu):
    while True:
        try: sp, a, r, s = q.get_nowait()
        except queue.Empty: return
        n = run_name(sp, a, r, s)
        rc = subprocess.call([sys.executable, "train_subset.py", "--split", sp, "--arch", a, "--recipe", r, "--seed", str(s)],
                             cwd=HERE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                             stdout=open(f"{EXP}/logs/{n}.log", "w"), stderr=subprocess.STDOUT)
        print(("ok  " if rc == 0 else "FAIL") + " " + n, flush=True)
ts = [threading.Thread(target=worker, args=(g,)) for g in range(8) for _ in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
print("ALL DONE", flush=True)
