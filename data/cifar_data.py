"""
CIFAR-10 / CIFAR-100 as numpy arrays (the Toronto server throttles/blocks downloads, so we
convert the Hugging Face parquet copies: uoft-cs/cifar10, uoft-cs/cifar100).

  python cifar_data.py --convert <raw_dir> <out_dir>      # parquet -> npz (one-off)
Then in code:
  ds = get_cifar(root, "cifar10", train=True, transform=...)
Label ids follow the original CIFAR order (same as torchvision).
"""
import io
import os
import sys

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

FILES = {  # (dataset, split) -> parquet name in raw_dir
    ("cifar10", True): "c10_train.parquet", ("cifar10", False): "c10_test.parquet",
    ("cifar100", True): "c100_train.parquet", ("cifar100", False): "c100_test.parquet",
}


def _npz_path(root, name, train):
    return os.path.join(root, f"{name}_{'train' if train else 'test'}.npz")


def convert_parquet(src, dst):
    import pyarrow.parquet as pq
    t = pq.read_table(src)
    cols = t.column_names
    label_col = "fine_label" if "fine_label" in cols else "label"
    img_col = "img" if "img" in cols else "image"
    imgs = t.column(img_col).to_pylist()
    labels = np.asarray(t.column(label_col).to_pylist(), dtype=np.int64)
    out = np.empty((len(imgs), 32, 32, 3), dtype=np.uint8)
    for i, im in enumerate(imgs):
        b = im["bytes"] if isinstance(im, dict) else im
        out[i] = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
    np.savez(dst, images=out, labels=labels)
    print(f"{src} -> {dst}: {out.shape}, {len(np.unique(labels))} classes, cols={cols}")


class CIFARArrays(Dataset):
    def __init__(self, root, name, train, transform=None):
        p = _npz_path(root, name, train)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} missing; run: python cifar_data.py --convert <raw_dir> {root}")
        d = np.load(p)
        self.images, self.targets = d["images"], d["labels"]
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[i])


def get_cifar(root, name, train, transform=None):
    return CIFARArrays(root, name, train, transform)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--convert":
        raw, out = sys.argv[2], sys.argv[3]
        os.makedirs(out, exist_ok=True)
        for (name, train), fn in FILES.items():
            convert_parquet(os.path.join(raw, fn), _npz_path(out, name, train))
    else:
        print(__doc__)
