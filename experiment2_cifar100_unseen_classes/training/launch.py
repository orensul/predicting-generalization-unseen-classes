"""Run all training jobs: 2 concurrent jobs per GPU, split S1 first, slow architectures first within a split.

  python launch.py                       # the six original architectures, all splits
  python launch.py S1 S2                 # only these splits
  python launch.py --extra               # the additional architectures of the size groups (common.EXTRA_ARCHS)
"""
import itertools, os, queue, subprocess, sys, threading
from common import ARCHS, RECIPES, SEEDS, SPLITS, HERE, EXP, run_name
from common import EXTRA_ARCHS
args = sys.argv[1:]
SLOW = ["DenseNet201", "DenseNet169", "ResNet34", "EfficientNetB0", "VGG11"] if "--extra" in args else \
       ["DenseNet121", "MobileNet", "ResNet50", "VGG19", "ResNet18", "VGG13"]
assert sorted(SLOW) == sorted(EXTRA_ARCHS if "--extra" in args else ARCHS)
splits = [x for x in args if x != "--extra"] or SPLITS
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
GPUS = [int(g) for g in os.environ.get("GPUS", "0,1,2,3,4,5,6,7").split(",")]        # e.g. GPUS=7 to use one GPU only
ts = [threading.Thread(target=worker, args=(g,)) for g in GPUS for _ in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
print("ALL DONE", flush=True)
