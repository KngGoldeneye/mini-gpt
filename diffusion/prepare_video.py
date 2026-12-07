"""Build a small video dataset: "moving digits" clips made from MNIST.

Each clip shows one MNIST digit (the label) bouncing around a 32x32 canvas for
T frames. Clips are saved channel-stacked, so the file holds images shaped
(N, H, W, T) that diffusion/train_image.py reads unchanged with --frames T.

  python -m diffusion.prepare_video --clips 20000 --frames 8 --out data_video/moving_digits.npz

MNIST is downloaded from the OSSCI mirror unless --mnist_dir already holds the
four idx files.
"""
import argparse
import gzip
import os
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"]


def load_mnist(mnist_dir):
    os.makedirs(mnist_dir, exist_ok=True)
    for name in MNIST_FILES:
        path = os.path.join(mnist_dir, name)
        if not os.path.exists(path):
            print(f"downloading {name}")
            urllib.request.urlretrieve(MNIST_URL + name, path)
    with gzip.open(os.path.join(mnist_dir, MNIST_FILES[0])) as f:
        imgs = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(os.path.join(mnist_dir, MNIST_FILES[1])) as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)
    return imgs, labels


def make_clips(digits, labels, n, frames, size=32, digit_size=20, max_speed=2.5, seed=0):
    """digits: (M, digit_size, digit_size) uint8. Returns (images (n, size, size, frames), labels (n,))."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, size, size, frames), dtype=np.uint8)
    lim = size - digit_size
    pick = rng.integers(0, len(digits), size=n)
    for i in range(n):
        pos = rng.uniform(0, lim, size=2)
        vel = rng.uniform(-max_speed, max_speed, size=2)
        d = digits[pick[i]]
        for t in range(frames):
            r, c = int(round(pos[0])), int(round(pos[1]))
            canvas = out[i, :, :, t]
            np.maximum(canvas[r:r + digit_size, c:c + digit_size], d,
                       out=canvas[r:r + digit_size, c:c + digit_size])
            pos += vel
            for ax in range(2):
                if pos[ax] < 0:
                    pos[ax], vel[ax] = -pos[ax], -vel[ax]
                elif pos[ax] > lim:
                    pos[ax], vel[ax] = 2 * lim - pos[ax], -vel[ax]
    return out, labels[pick]


def resize_digits(imgs, size):
    t = torch.from_numpy(np.array(imgs)).float()[:, None] / 255.0
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return (t[:, 0].clamp(0, 1) * 255).round().byte().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist_dir", default="data_video/mnist")
    ap.add_argument("--out", default="data_video/moving_digits.npz")
    ap.add_argument("--clips", type=int, default=20000)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    imgs, labels = load_mnist(args.mnist_dir)
    digits = resize_digits(imgs, 20)
    clips, y = make_clips(digits, labels, args.clips, args.frames, size=args.size, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, images=clips, labels=y)
    print(f"wrote {args.out}: clips {clips.shape} (N, H, W, frames), classes 10")


if __name__ == "__main__":
    main()
