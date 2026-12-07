"""Generate images from a trained checkpoint.

  python -m diffusion.sample_image --ckpt checkpoints_image/last.pt --out samples.png
  python -m diffusion.sample_image --ckpt checkpoints_image/last.pt --classes 3,8 --per_class 16 --guidance 3
"""
import argparse

import os

import numpy as np
import torch

from diffusion import video
from diffusion.gaussian import Diffusion
from diffusion.unet import UNet, UNetConfig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="samples.png")
    ap.add_argument("--classes", default="", help="comma-separated class ids (default: all)")
    ap.add_argument("--per_class", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps (more = slower, usually better)")
    ap.add_argument("--eta", type=float, default=0.0, help="0 = deterministic DDIM, 1 = DDPM-like noise")
    ap.add_argument("--guidance", type=float, default=2.0, help="classifier-free guidance scale (1 = no guidance)")
    ap.add_argument("--raw_out", default="", help="also save the samples in [0,1] and their class labels to this .npz")
    ap.add_argument("--gif_dir", default="", help="video checkpoints: also write one animated GIF per clip here")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    cfg = UNetConfig.from_dict(ck["model_cfg"])
    model = UNet(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    diffusion = Diffusion(T=ck["diffusion"]["T"], schedule=ck["diffusion"]["schedule"], device=device)

    classes = [int(c) for c in args.classes.split(",")] if args.classes else list(range(cfg.num_classes))
    g = torch.Generator(device=device).manual_seed(args.seed)
    y = torch.tensor(classes, device=device).repeat_interleave(args.per_class)
    x = diffusion.sample(model, y, (len(y), cfg.in_ch, cfg.img_size, cfg.img_size),
                         steps=args.steps, eta=args.eta, guidance=args.guidance, generator=g)
    frames = ck.get("frames", 1)
    video.save_grid((x + 1) / 2, args.out, frames=frames, nrow=args.per_class)
    if args.raw_out:
        np.savez(args.raw_out, images=((x + 1) / 2).clamp(0, 1).cpu().numpy().astype(np.float32),
                 labels=y.cpu().numpy())
    if frames > 1 and args.gif_dir:
        os.makedirs(args.gif_dir, exist_ok=True)
        clips = video.split_frames((x + 1) / 2, frames).reshape(len(y), frames, 1, cfg.img_size, cfg.img_size)
        for i, c in enumerate(clips):
            video.save_gif(c, os.path.join(args.gif_dir, f"clip_{i:03d}_digit{int(y[i])}.gif"), fps=args.fps)
        print(f"wrote {len(clips)} GIFs to {args.gif_dir}")
    print(f"wrote {args.out}: class ids per row = {classes}, step {ck['step']}")


if __name__ == "__main__":
    main()
