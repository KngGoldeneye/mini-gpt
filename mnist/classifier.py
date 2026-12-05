"""Small CNN digit classifier for MNIST, plus a helper that returns class probabilities.

  python -m mnist.classifier train --data data_mnist/mnist_train.npz --out checkpoints_mnist/classifier.pt
  python -m mnist.classifier eval --data data_mnist/mnist_test.npz --ckpt checkpoints_mnist/classifier.pt

Use from Python:
  model = load_classifier("checkpoints_mnist/classifier.pt", device)
  probs = predict_proba(model, images)   # (N, 10) numpy float32
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 7x7
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, 10),
        )

    def forward(self, x):
        """x: float (N, 1, 28, 28) with values in [0, 1]. Returns logits (N, 10)."""
        x = (x - 0.1307) / 0.3081  # MNIST mean/std
        return self.head(self.features(x))


def to_tensor(images):
    """Accepts numpy or torch arrays shaped (N,28,28), (N,28,28,1) or (N,1,28,28).

    uint8 input is scaled from 0..255 to 0..1; float input is taken as already in
    0..1 and clamped (diffusion samples in [-1, 1] should be mapped with (x+1)/2 first).
    """
    if isinstance(images, np.ndarray):
        images = torch.from_numpy(np.ascontiguousarray(images))
    x = images.float()
    if images.dtype == torch.uint8:
        x = x / 255.0
    x = x.clamp(0.0, 1.0)
    if x.dim() == 4 and x.shape[-1] == 1:       # NHWC
        x = x.permute(0, 3, 1, 2)
    elif x.dim() == 3:                           # N,H,W
        x = x[:, None]
    assert x.shape[1:] == (1, 28, 28), f"expected (N,28,28) images, got {tuple(images.shape)}"
    return x


def load_classifier(ckpt, device="cpu"):
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model.eval()


@torch.no_grad()
def predict_proba(model, images, batch=512):
    """Class probabilities for a batch of 28x28 images. Returns numpy (N, 10) float32."""
    device = next(model.parameters()).device
    x = to_tensor(images)
    out = []
    for i in range(0, len(x), batch):
        logits = model(x[i:i + batch].to(device))
        out.append(F.softmax(logits, dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 10), np.float32)


@torch.no_grad()
def accuracy(model, images, labels, batch=512):
    probs = predict_proba(model, images, batch)
    return float((probs.argmax(1) == np.asarray(labels)).mean())


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    d = np.load(args.data)
    images, labels = d["images"], d["labels"]
    model = DigitCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(images)
    steps_per_epoch = n // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * steps_per_epoch)
    x_all = to_tensor(images)
    y_all = torch.from_numpy(labels).long()
    t0 = time.process_time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        total, correct, loss_sum = 0, 0, 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            x = x_all[idx]
            # small random shifts (up to 2 px) as light augmentation
            dx, dy = np.random.randint(-2, 3, size=2)
            x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
            logits = model(x)
            loss = F.cross_entropy(logits, y_all[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_all[idx]).sum().item()
            total += len(idx)
        print(f"epoch {epoch + 1}/{args.epochs} loss {loss_sum / total:.4f} "
              f"train_acc {correct / total:.4f} cpu_s {time.process_time() - t0:.0f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "epochs": args.epochs, "train_cpu_seconds": time.process_time() - t0}, args.out)
    print(f"saved {args.out}; training CPU time {time.process_time() - t0:.0f}s")


def evaluate(args):
    torch.set_num_threads(args.threads)
    model = load_classifier(args.ckpt)
    d = np.load(args.data)
    acc = accuracy(model, d["images"], d["labels"])
    print(f"accuracy {acc * 100:.2f}% on {len(d['labels'])} images from {args.data}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data_mnist/mnist_train.npz")
    t.add_argument("--out", default="checkpoints_mnist/classifier.pt")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=2)
    t.set_defaults(fn=train)
    e = sub.add_parser("eval")
    e.add_argument("--data", default="data_mnist/mnist_test.npz")
    e.add_argument("--ckpt", default="checkpoints_mnist/classifier.pt")
    e.add_argument("--threads", type=int, default=2)
    e.set_defaults(fn=evaluate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
