"""Download the ImageNet-1k validation set (50,000 images) for the markers of experiment 1.

The Hugging Face dataset ILSVRC/imagenet-1k is gated: accept its terms on the dataset page and log in first
(`huggingface-cli login`).

  python download_imagenet_val.py
Writes pretrained/imagenet_val/data/validation-*.parquet (about 6.3 GB) next to this file.
"""
import os
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
snapshot_download("ILSVRC/imagenet-1k", repo_type="dataset", local_dir=os.path.join(HERE, "pretrained", "imagenet_val"),
                  allow_patterns=["data/validation-*", "classes.py"], max_workers=4)
