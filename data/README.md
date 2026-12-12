# Data

No dataset is stored in git. The scripts below download everything into this directory.

| File | What it does |
|---|---|
| `download_cifar100.py` | Experiment 2. Downloads CIFAR-100 from the Hugging Face mirror `uoft-cs/cifar100` into `hf_raw/` and converts it to `cifar100_train.npz` and `cifar100_test.npz` (uint8 images, fine labels). The raw parquet is kept because it holds the superclass labels used for split S3. |
| `cifar_data.py` | Parquet-to-array conversion used by the script above, and a small `Dataset` class over the arrays. |
| `download_imagenet_val.py` | Experiment 1. Downloads the 50,000 ImageNet-1k validation images (about 6.3 GB) into `pretrained/imagenet_val/`. The dataset is gated on Hugging Face: accept its terms and run `huggingface-cli login` first. |

The 7 downstream datasets of experiment 1 are downloaded into `pretrained/` by
`../experiment1_pretrained_imagenet/linear_probing/download_data.py`.

Expected layout after downloading:

```
data/
  cifar100_train.npz  cifar100_test.npz
  hf_raw/c100_train.parquet  hf_raw/c100_test.parquet
  pretrained/imagenet_val/data/validation-*.parquet
  pretrained/{flowers102,stanford_cars,oxford_pets,food101,dtd,ham10000}/data/*.parquet
  pretrained/fgvc_aircraft/
```
