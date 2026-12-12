"""Download CIFAR-100 (Hugging Face mirror uoft-cs/cifar100, the Toronto server throttles) and convert it to
the arrays used by experiment 2.

  python download_cifar100.py
Writes, next to this file:
  hf_raw/c100_train.parquet, hf_raw/c100_test.parquet   (raw parquet; also holds the superclass labels)
  cifar100_train.npz, cifar100_test.npz                 (images uint8 (N, 32, 32, 3), labels int64 = fine label)
"""
import os, shutil
from huggingface_hub import hf_hub_download
from cifar_data import convert_parquet

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "hf_raw"), exist_ok=True)
for split in ["train", "test"]:
    raw = os.path.join(HERE, "hf_raw", f"c100_{split}.parquet")
    if not os.path.exists(raw):
        shutil.copy(hf_hub_download("uoft-cs/cifar100", f"cifar100/{split}-00000-of-00001.parquet", repo_type="dataset"), raw)
    out = os.path.join(HERE, f"cifar100_{split}.npz")
    if not os.path.exists(out):
        convert_parquet(raw, out)
