"""Generate images from a trained checkpoint.

  python -m diffusion.sample_image --ckpt checkpoints_image/last.pt --out samples.png
  python -m diffusion.sample_image --ckpt checkpoints_image/last.pt --classes 3,8 --per_class 16 --guidance 3
"""
import argparse

import torch
import torchvision.utils as vutils

from diffusion.gaussian import Diffusion
from diffusion.unet import UNet, UNetConfig

CIFAR10_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="samples.png")
    ap.add_argument("--classes", default="", help="comma-separated class ids (default: all)")
    ap.add_argument("--per_class", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps (more = slower, usually better)")
    ap.add_argument("--eta", type=float, default=0.0, help="0 = deterministic DDIM, 1 = DDPM-like noise")
    ap.add_argument("--guidance", type=float, default=2.0, help="classifier-free guidance scale (1 = no guidance)")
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
    vutils.save_image((x + 1) / 2, args.out, nrow=args.per_class)
    names = [CIFAR10_NAMES[c] if cfg.num_classes == 10 else str(c) for c in classes]
    print(f"wrote {args.out}: rows = {names}, step {ck['step']}")


if __name__ == "__main__":
    main()
