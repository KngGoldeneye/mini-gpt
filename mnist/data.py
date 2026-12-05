"""MNIST loading: download the gzip idx files and convert them to npz.

  python -m mnist.data --raw data_mnist/raw --out data_mnist

Writes data_mnist/mnist_train.npz and data_mnist/mnist_test.npz with
  images: uint8 (N, 28, 28, 1)
  labels: int64 (N,)
The raw idx files are read without any third-party package.
"""
import argparse
import gzip
import os
import struct
import urllib.request

import numpy as np

BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def download(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    for name in FILES:
        dst = os.path.join(raw_dir, name)
        if not os.path.exists(dst):
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE_URL + name, dst + ".part")
            os.replace(dst + ".part", dst)


def read_idx_images(path):
    """IDX image file: 16-byte header (magic 2051, count, rows, cols), then uint8 pixels."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic, n, rows, cols = struct.unpack(">IIII", data[:16])
    assert magic == 2051, f"bad image magic {magic} in {path}"
    return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, rows, cols)


def read_idx_labels(path):
    """IDX label file: 8-byte header (magic 2049, count), then uint8 labels."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic, n = struct.unpack(">II", data[:8])
    assert magic == 2049, f"bad label magic {magic} in {path}"
    labels = np.frombuffer(data, dtype=np.uint8, offset=8)
    assert len(labels) == n
    return labels.astype(np.int64)


def load_split(raw_dir, split):
    prefix = "train" if split == "train" else "t10k"
    images = read_idx_images(os.path.join(raw_dir, f"{prefix}-images-idx3-ubyte.gz"))
    labels = read_idx_labels(os.path.join(raw_dir, f"{prefix}-labels-idx1-ubyte.gz"))
    assert len(images) == len(labels)
    return images[..., None], labels  # (N, 28, 28, 1) uint8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data_mnist/raw")
    ap.add_argument("--out", default="data_mnist")
    args = ap.parse_args()
    download(args.raw)
    os.makedirs(args.out, exist_ok=True)
    for split in ["train", "test"]:
        images, labels = load_split(args.raw, split)
        dst = os.path.join(args.out, f"mnist_{split}.npz")
        np.savez(dst, images=images, labels=labels)
        print(f"{dst}: images {images.shape} {images.dtype}, labels {labels.shape}, "
              f"counts {np.bincount(labels, minlength=10).tolist()}")


if __name__ == "__main__":
    main()
