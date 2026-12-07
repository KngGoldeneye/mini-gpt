"""Train the caption-conditioned video model on synthetic shape clips.

  python3 -m diffusion.train_text_video --out checkpoints_text_video --minutes 60

Builds the dataset first if data_text_video/shapes.npz is missing. Flips are
off by default: mirroring a clip would swap "left" and "right".
"""
import argparse
import copy
import os
import time

import numpy as np
import torch

from diffusion import text_video as tv
from diffusion.gaussian import Diffusion
from diffusion.unet import UNetConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_text_video/shapes.npz")
    ap.add_argument("--clips", type=int, default=10000)
    ap.add_argument("--out", default="checkpoints_text_video")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--ch_mult", default="1,2,2")
    ap.add_argument("--attn_res", default="16")
    ap.add_argument("--cond_dim", type=int, default=128)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=100000000)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--cfg_drop", type=float, default=0.1)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--sample_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def ensure_dataset(path, clips):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        images, tokens = tv.make_dataset(clips, seed=0)
        np.savez_compressed(path, images=images, tokens=tokens)
        print(f"built {path}: {images.shape}")


def save_ckpt(path, ema, cfg, step, optim, diffusion):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "kind": "text_video",
        "model": ema.state_dict(),
        "model_cfg": cfg.to_dict(),
        "diffusion": {"T": diffusion.T, "schedule": diffusion.schedule},
        "step": step,
        "optim": optim.state_dict(),
    }, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def save_samples(model, diffusion, path, device, steps=50, guidance=2.0):
    """One clip per colour/shape/direction combination (first 8 captions), frames in a row."""
    from diffusion.video import save_grid
    prompts = [(c, s, d) for c in tv.COLORS for s in tv.SHAPES for d in tv.DIRECTIONS][:8]
    tokens = torch.tensor([tv.tokenize(tv.caption(*p)) for p in prompts], device=device)
    x = diffusion.sample(model, tokens, (len(prompts), tv.FRAMES * tv.CHANNELS, tv.SIZE, tv.SIZE),
                         steps=steps, guidance=guidance, null_y=torch.zeros_like(tokens))
    save_grid((x + 1) / 2, path, frames=tv.FRAMES, nrow=tv.FRAMES)
    model.train()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ensure_dataset(args.data, args.clips)

    d = np.load(args.data)
    images = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous().to(device)
    tokens = torch.from_numpy(d["tokens"]).long().to(device)
    print(f"data: images {tuple(images.shape)}, tokens {tuple(tokens.shape)}, device {device}")

    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        cfg = UNetConfig.from_dict(ck["model_cfg"])
        step0 = ck["step"]
    else:
        ck = None
        cfg = tv.video_config(ch=args.ch, ch_mult=tuple(int(v) for v in args.ch_mult.split(",")),
                              attn_res=tuple(int(v) for v in args.attn_res.split(",") if v),
                              cond_dim=args.cond_dim)
        step0 = 0

    model = tv.CaptionVideoModel(cfg).to(device)
    if ck is not None:
        model.load_state_dict(ck["model"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params / 1e6:.2f}M params, in_ch {cfg.in_ch}, cond_dim {cfg.cond_dim}")

    diffusion = Diffusion(T=args.T, schedule=args.schedule, device=device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    if ck is not None and "optim" in ck:
        optim.load_state_dict(ck["optim"])

    os.makedirs(args.out, exist_ok=True)
    last_path = os.path.join(args.out, "last.pt")
    step = step0
    t0 = start_time = time.time()
    run_loss, run_n = 0.0, 0
    n = images.shape[0]

    while step < args.steps:
        idx = torch.randint(0, n, (args.batch,), device=device)
        x = images[idx].float() / 127.5 - 1.0
        y = tokens[idx].clone()
        drop = torch.rand(args.batch, device=device) < args.cfg_drop
        y[drop] = tv.PAD  # empty caption for classifier-free guidance

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in optim.param_groups:
            g["lr"] = lr

        loss = diffusion.loss(model, x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

        with torch.no_grad():
            dec = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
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
        last = out_of_time
        if step % args.ckpt_every == 0 or last:
            save_ckpt(last_path, ema, cfg, step, optim, diffusion)
        if step % args.sample_every == 0 or last:
            save_samples(ema, diffusion, os.path.join(args.out, f"samples_{step:07d}.png"), device)
        if out_of_time:
            print(f"time limit of {args.minutes} min reached", flush=True)
            break

    print(f"done at step {step}; checkpoint {last_path}")


if __name__ == "__main__":
    main()
