"""Generate video clips from captions and score them against the prompts.

  python3 -m diffusion.sample_text_video --ckpt checkpoints_text_video/last.pt \
      --prompts "a red circle moving left; a blue square moving up" --per_prompt 4 \
      --out samples/text_video_grid.png --gif_dir samples/text_video_gifs

Prompts must use the vocabulary in diffusion/text_video.py (colours, shapes,
directions). Without --prompts, every colour/shape/direction combination is
generated once and scored.
"""
import argparse
import itertools
import os
import re

import torch

from diffusion import text_video as tv
from diffusion.gaussian import Diffusion
from diffusion.unet import UNetConfig
from diffusion.video import save_gif, save_grid

PROMPT_RE = re.compile(r"^a (\w+) (\w+) moving (\w+)$")


def parse_prompt(text):
    m = PROMPT_RE.match(text.strip().lower())
    if not m:
        raise ValueError(f"prompt must look like 'a <color> <shape> moving <direction>': {text!r}")
    c, s, d = m.groups()
    if c not in tv.COLORS or s not in tv.SHAPES or d not in tv.DIRECTIONS:
        raise ValueError(f"unknown word in prompt {text!r}; colours {list(tv.COLORS)}, "
                         f"shapes {tv.SHAPES}, directions {list(tv.DIRECTIONS)}")
    return c, s, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompts", default="", help="semicolon-separated captions (default: all combinations)")
    ap.add_argument("--per_prompt", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="samples/text_video_grid.png")
    ap.add_argument("--gif_dir", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    if ck.get("kind") != "text_video":
        raise SystemExit(f"{args.ckpt} is not a text-video checkpoint")
    cfg = UNetConfig.from_dict(ck["model_cfg"])
    model = tv.CaptionVideoModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    diffusion = Diffusion(T=ck["diffusion"]["T"], schedule=ck["diffusion"]["schedule"], device=device)

    if args.prompts:
        prompts = [parse_prompt(p) for p in args.prompts.split(";") if p.strip()]
    else:
        prompts = list(itertools.product(tv.COLORS, tv.SHAPES, tv.DIRECTIONS))
    expanded = [p for p in prompts for _ in range(args.per_prompt)]
    tokens = torch.tensor([tv.tokenize(tv.caption(*p)) for p in expanded], device=device)

    g = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        x = diffusion.sample(model, tokens, (len(expanded), cfg.in_ch, cfg.img_size, cfg.img_size),
                             steps=args.steps, guidance=args.guidance, generator=g,
                             null_y=torch.zeros_like(tokens))
    x01 = ((x + 1) / 2).clamp(0, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_grid(x01, args.out, frames=tv.FRAMES, nrow=args.per_prompt)

    # Channels are frame-major (frame t, colour c -> channel t*3 + c), so split frames first.
    clips = (x01 * 255).round().byte().reshape(len(expanded), tv.FRAMES, tv.CHANNELS, tv.SIZE, tv.SIZE)
    clips = clips.permute(0, 1, 3, 4, 2).cpu().numpy()  # (N, T, H, W, 3)
    if args.gif_dir:
        os.makedirs(args.gif_dir, exist_ok=True)
        for i, (clip, p) in enumerate(zip(clips, expanded)):
            name = f"{i:03d}_{p[0]}_{p[1]}_{p[2]}.gif"
            save_gif(torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255, os.path.join(args.gif_dir, name))

    scores = tv.score_clips(clips, expanded)
    print(f"wrote {args.out} ({len(expanded)} clips, step {ck['step']})")
    print("match rate vs prompt: " + ", ".join(f"{k} {v:.1%}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
