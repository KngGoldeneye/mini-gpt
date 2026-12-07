"""Convert the CIFAR-10 train split (parquet, as published on Hugging Face) to a
compact .npz file for diffusion/train_image.py.

Usage:
  python -m diffusion.prepare_cifar --parquet data_image/cifar10_train.parquet \
      --out data_image/cifar10_train.npz

Download the parquet first (the Hugging Face dataset uoft-cs/cifar10):
  curl -L -o data_image/cifar10_train.parquet \
    https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet
"""
import argparse
import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data_image/cifar10_train.parquet")
    ap.add_argument("--out", default="data_image/cifar10_train.npz")
    args = ap.parse_args()

    table = pq.read_table(args.parquet)
    imgs = table.column("img").to_pylist()
    labels = np.asarray(table.column("label").to_pylist(), dtype=np.int64)

    images = np.stack([
        np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB"), dtype=np.uint8)
        for d in imgs
    ])
    np.savez_compressed(args.out, images=images, labels=labels)
    print(f"wrote {args.out}: images {images.shape} {images.dtype}, labels {labels.shape}, "
          f"classes {int(labels.max()) + 1}")


if __name__ == "__main__":
    main()
