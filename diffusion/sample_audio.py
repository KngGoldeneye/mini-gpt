"""Generate tones from captions, convert them to WAV files, and score them.

  python3 -m diffusion.sample_audio --ckpt checkpoints_audio/last.pt --per_prompt 4 \
      --out samples/audio_spectrograms.png --wav_dir samples/audio_wav

Captions use the vocabulary in diffusion/audio.py: "a <low|high> <pure|buzzy> tone".
Without --prompts, all four combinations are generated and scored.
"""
import argparse
import itertools
import os
import re
import wave

import numpy as np
import torch

from diffusion import audio as au
from diffusion.gaussian import Diffusion
from diffusion.unet import UNetConfig
from diffusion.video import save_grid

PROMPT_RE = re.compile(r"^a (\w+) (\w+) tone$")


def parse_prompt(text):
    m = PROMPT_RE.match(text.strip().lower())
    if not m:
        raise ValueError(f"prompt must look like 'a <low|high> <pure|buzzy> tone': {text!r}")
    p, k = m.groups()
    if p not in au.PITCH_HZ or k not in au.TIMBRES:
        raise ValueError(f"unknown word in {text!r}; pitches {list(au.PITCH_HZ)}, timbres {au.TIMBRES}")
    return p, k


def write_wav(path, x, sr=au.SR):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompts", default="", help="semicolon-separated captions (default: all combinations)")
    ap.add_argument("--per_prompt", type=int, default=4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--gl_iters", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="samples/audio_spectrograms.png")
    ap.add_argument("--wav_dir", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    if ck.get("kind") != "audio":
        raise SystemExit(f"{args.ckpt} is not an audio checkpoint")
    cfg = UNetConfig.from_dict(ck["model_cfg"])
    model = au.CaptionAudioModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    diffusion = Diffusion(T=ck["diffusion"]["T"], schedule=ck["diffusion"]["schedule"], device=device)

    if args.prompts:
        prompts = [parse_prompt(p) for p in args.prompts.split(";") if p.strip()]
    else:
        prompts = list(itertools.product(au.PITCH_HZ, au.TIMBRES))
    expanded = [p for p in prompts for _ in range(args.per_prompt)]
    tokens = torch.tensor([au.tokenize(au.caption(*p)) for p in expanded], device=device)

    g = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        x = diffusion.sample(model, tokens, (len(expanded), 1, au.BINS, au.FRAMES),
                             steps=args.steps, guidance=args.guidance, generator=g,
                             null_y=torch.zeros_like(tokens))
    x01 = ((x + 1) / 2).clamp(0, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_grid(x01, args.out, frames=1, nrow=args.per_prompt)

    specs = x.squeeze(1).cpu().numpy()
    waves = [au.griffin_lim(s, iters=args.gl_iters, seed=args.seed + i) for i, s in enumerate(specs)]
    if args.wav_dir:
        os.makedirs(args.wav_dir, exist_ok=True)
        for i, (w, p) in enumerate(zip(waves, expanded)):
            write_wav(os.path.join(args.wav_dir, f"{i:03d}_{p[0]}_{p[1]}.wav"), w)

    scores = au.score_waves(waves, expanded)
    print(f"wrote {args.out} ({len(expanded)} clips, step {ck['step']})")
    print("match rate vs prompt: " + ", ".join(f"{k} {v:.1%}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
