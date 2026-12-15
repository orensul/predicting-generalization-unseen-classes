"""Run all training jobs of experiment 3: 3 architectures x 24 settings x 3 seeds x 3 splits, 2 concurrent jobs per GPU,
long runs first. EXP3_DATASET=nuscenes trains on the nuScenes crops instead of the nuImages crops.

  python launch.py [S1 S2 S3]
Finished runs are skipped. Logs go to ../logs/. GPUS=0,1,2 restricts the GPUs used (default: 0-7).
ARCHS=ViT-S restricts the architectures (default: all), JOBS_PER_GPU=1 the concurrent jobs per GPU (default: 2).
"""
import itertools, os, queue, subprocess, sys, threading
from nuim_common import ARCHS, CONFIGS, HERE, LOGS, RUNS, SEEDS, SPLITS, run_name
splits = sys.argv[1:] or SPLITS
ARCHS = os.environ.get("ARCHS", ",".join(ARCHS)).split(",")
q = queue.Queue()
for sp in splits:
    for c, a, s in itertools.product(sorted(CONFIGS, key=lambda c: -c["epochs"]), ARCHS, SEEDS):
        if not os.path.exists(f"{RUNS}/{run_name(sp, a, c['tag'], s)}/features.npz"): q.put((sp, a, c, s))
print(q.qsize(), "jobs", flush=True); os.makedirs(LOGS, exist_ok=True)
def worker(gpu):
    while True:
        try: sp, a, c, s = q.get_nowait()
        except queue.Empty: return
        n = run_name(sp, a, c["tag"], s)
        rc = subprocess.call([sys.executable, "train.py", "--split", sp, "--arch", a, "--recipe", c["recipe"], "--epochs", str(c["epochs"]),
                              "--lr", str(c["lr"]), "--wd", str(c["wd"]), "--seed", str(s)],
                             cwd=HERE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                             stdout=open(f"{LOGS}/{n}.log", "w"), stderr=subprocess.STDOUT)
        print(("ok  " if rc == 0 else "FAIL") + " " + n, flush=True)
GPUS = [int(g) for g in os.environ.get("GPUS", "0,1,2,3,4,5,6,7").split(",")]
ts = [threading.Thread(target=worker, args=(g,)) for g in GPUS for _ in range(int(os.environ.get("JOBS_PER_GPU", 2)))]
[t.start() for t in ts]; [t.join() for t in ts]
print("ALL DONE", flush=True)
