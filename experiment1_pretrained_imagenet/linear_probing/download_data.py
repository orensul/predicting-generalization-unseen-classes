"""Download the 7 downstream datasets for the pretrained-model experiment (Chou et al. Sec. 4).
HF parquet mirrors keep the official splits; FGVC-Aircraft comes from torchvision (Oxford VGG)."""
import os, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "pretrained")   # <repo>/data/pretrained
HF = {  # name -> (repo, split prefixes)
    "flowers102": ("dpdl-benchmark/oxford_flowers102", ["train", "validation", "test"]),
    "stanford_cars": ("tanganke/stanford_cars", ["train", "test"]),
    "oxford_pets": ("timm/oxford-iiit-pet", ["train", "test"]),
    "food101": ("ethz/food101", ["train", "validation"]),
    "dtd": ("jxie/dtd", ["train", "validation", "test"]),
    "ham10000": ("marmal88/skin_cancer", ["train", "validation", "test"]),
}

def hf(name):
    repo, splits = HF[name]
    snapshot_download(repo, repo_type="dataset", local_dir=os.path.join(ROOT, name),
                      allow_patterns=[f"data/{s}-*" for s in splits] + ["*.csv", "README.md"], max_workers=4)
    print("done", name, flush=True)

def aircraft():
    import torchvision
    for split in ["trainval", "test"]:
        torchvision.datasets.FGVCAircraft(os.path.join(ROOT, "fgvc_aircraft"), split=split, download=True)
    print("done fgvc_aircraft", flush=True)

if __name__ == "__main__":
    with ThreadPoolExecutor(7) as ex:
        futs = [ex.submit(hf, n) for n in HF] + [ex.submit(aircraft)]
        for f in futs:
            try: f.result()
            except Exception as e: print("FAILED", repr(e)[:300], flush=True)
