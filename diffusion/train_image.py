"""Train a class-conditional image diffusion model.

Example (Colab T4 or any CUDA GPU):
  python -m diffusion.prepare_cifar
  python -m diffusion.train_image --steps 100000 --out checkpoints_image

Resume after a stop:
  python -m diffusion.train_image --resume checkpoints_image/last.pt --out checkpoints_image

Checkpoints hold the EMA weights (used for sampling) plus the config needed to
rebuild the network, so sample_image.py needs only the checkpoint path.
"""
import argparse
import copy
import math
import os
import time

import numpy as np
import torch

from diffusion import video
from diffusion.gaussian import Diffusion
from diffusion.unet import UNet, UNetConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_image/cifar10_train.npz")
    ap.add_argument("--out", default="checkpoints_image")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--ch_mult", default="1,2,2")
    ap.add_argument("--num_res", type=int, default=2)
    ap.add_argument("--attn_res", default="16")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--resume_dropout", type=float, default=None, help="override dropout when resuming (the checkpoint stores the old value)")
    ap.add_argument("--min_snr", type=float, default=0.0, help="min-SNR loss weighting gamma (0 = off; 5 is typical)")
    ap.add_argument("--decay", action="store_true", help="cosine-decay the learning rate to zero by the --minutes limit")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many wall-clock minutes (0 = no limit); saves a checkpoint")
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--flip", type=float, default=0.5, help="prob. of a horizontal flip per sample (use 0 for digits)")
    ap.add_argument("--cfg_drop", type=float, default=0.1, help="prob. of replacing the label with the null label")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--sample_every", type=int, default=10000)
    ap.add_argument("--frames", type=int, default=1, help="frames per clip (video); the data holds frames*channels channels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def load_data(path, device):
    d = np.load(path)
    images = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous().to(device)  # uint8 N,3,H,W
    labels = torch.from_numpy(d["labels"]).long().to(device)
    return images, labels, int(labels.max().item()) + 1


def to_model_range(u8):
    return u8.float() / 127.5 - 1.0


def save_ckpt(path, model_ema, cfg, step, optim, diffusion, frames):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "model": model_ema.state_dict(),
        "model_cfg": cfg.to_dict(),
        "diffusion": {"T": diffusion.T, "schedule": diffusion.schedule},
        "step": step,
        "frames": frames,
        "optim": optim.state_dict(),
    }, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def save_samples(model, diffusion, path, device, frames=1, per_class=8, steps=50, guidance=2.0):
    model.eval()
    ncls = model.cfg.num_classes
    y = torch.arange(ncls, device=device).repeat_interleave(per_class)
    x = diffusion.sample(model, y, (len(y), model.cfg.in_ch, model.cfg.img_size, model.cfg.img_size),
                         steps=steps, guidance=guidance)
    video.save_grid((x + 1) / 2, path, frames=frames, nrow=per_class)
    model.train()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    images, labels, num_classes = load_data(args.data, device)
    print(f"data: {tuple(images.shape)}, {num_classes} classes, frames {args.frames}, device {device}")

    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        cfg = UNetConfig.from_dict(ck["model_cfg"])
        if args.resume_dropout is not None:
            cfg.dropout = args.resume_dropout
        step0 = ck["step"]
        frames = ck.get("frames", 1)
    else:
        cfg = UNetConfig(img_size=images.shape[-1], in_ch=images.shape[1], ch=args.ch,
                         ch_mult=tuple(int(v) for v in args.ch_mult.split(",")),
                         num_res=args.num_res,
                         attn_res=tuple(int(v) for v in args.attn_res.split(",") if v),
                         dropout=args.dropout, num_classes=num_classes)
        ck, step0 = None, 0
        frames = args.frames

    model = UNet(cfg).to(device)
    if ck is not None:
        model.load_state_dict(ck["model"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params / 1e6:.2f}M params, config {cfg.to_dict()}")

    diffusion = Diffusion(T=args.T, schedule=args.schedule, device=device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    if ck is not None and "optim" in ck:
        optim.load_state_dict(ck["optim"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(args.out, exist_ok=True)
    last_path = os.path.join(args.out, "last.pt")
    step = step0
    t0 = start_time = time.time()
    run_loss, run_n = 0.0, 0

    while step < args.steps:
        idx = torch.randint(0, images.shape[0], (args.batch,), device=device)
        x = to_model_range(images[idx])
        flip = torch.rand(args.batch, device=device) < args.flip
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        y = labels[idx].clone()
        y[torch.rand(args.batch, device=device) < args.cfg_drop] = num_classes  # null label

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        if args.decay and args.minutes > 0:
            frac = min(1.0, (time.time() - start_time) / (args.minutes * 60))
            lr *= 0.5 * (1.0 + math.cos(math.pi * frac))
        for g in optim.param_groups:
            g["lr"] = lr

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = diffusion.loss(model, x, y, min_snr_gamma=args.min_snr)
        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()

        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))  # EMA warms up over the first steps
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        step += 1
        run_loss += loss.item()
        run_n += 1

        if step % args.log_every == 0:
            el = time.time() - t0
            print(f"step {step} loss {run_loss / run_n:.4f} lr {lr:.2e} "
                  f"{args.log_every / max(el, 1e-6):.2f} it/s", flush=True)
            t0, run_loss, run_n = time.time(), 0.0, 0

        out_of_time = args.minutes > 0 and time.time() - start_time > args.minutes * 60
        last = step == args.steps or out_of_time
        if step % args.ckpt_every == 0 or last:
            save_ckpt(last_path, ema, cfg, step, optim, diffusion, frames)
        if step % args.sample_every == 0 or last:
            save_samples(ema, diffusion, os.path.join(args.out, f"samples_{step:07d}.png"), device, frames=frames)
        if out_of_time:
            print(f"time limit of {args.minutes} min reached", flush=True)
            break

    print(f"done at step {step}; checkpoint {last_path}")


if __name__ == "__main__":
    main()
