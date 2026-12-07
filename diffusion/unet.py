"""Class-conditional U-Net for denoising diffusion on small images.

Predicts the noise added to an image at a given timestep. The class embedding
has one extra "null" index (num_classes) used for classifier-free guidance:
during training the label is replaced with the null index some of the time,
so the same network can also be run unconditionally at sampling time.
"""
import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UNetConfig:
    img_size: int = 32
    in_ch: int = 3
    ch: int = 128
    ch_mult: tuple = (1, 2, 2)
    num_res: int = 2
    attn_res: tuple = (16,)
    dropout: float = 0.1
    num_classes: int = 10
    cond_dim: int = 0  # >0: condition on a float vector (e.g. a caption embedding) instead of a class index

    def to_dict(self):
        d = asdict(self)
        d["ch_mult"] = list(self.ch_mult)
        d["attn_res"] = list(self.attn_res)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["ch_mult"] = tuple(d["ch_mult"])
        d["attn_res"] = tuple(d["attn_res"])
        return cls(**d)


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([args.sin(), args.cos()], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def norm(c):
    return nn.GroupNorm(math.gcd(c, 32), c)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = norm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    """Single-head self-attention over the spatial positions."""

    def __init__(self, ch):
        super().__init__()
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).permute(1, 0, 3, 2).unbind(0)
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        out = out.permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.proj(out)


class Level(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()
        self.resample = None


class UNet(nn.Module):
    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        ch = cfg.ch
        emb_dim = 4 * ch
        self.ch = ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        if cfg.cond_dim > 0:
            self.cond_proj = nn.Linear(cfg.cond_dim, emb_dim)
        else:
            self.class_emb = nn.Embedding(cfg.num_classes + 1, emb_dim)
        self.conv_in = nn.Conv2d(cfg.in_ch, ch, 3, padding=1)

        # Encoder. Track the channel count of every skip connection.
        self.down = nn.ModuleList()
        skip_ch = [ch]
        cur, res = ch, cfg.img_size
        L = len(cfg.ch_mult)
        for li, m in enumerate(cfg.ch_mult):
            level = Level()
            for _ in range(cfg.num_res):
                level.blocks.append(ResBlock(cur, ch * m, emb_dim, cfg.dropout))
                level.attns.append(AttnBlock(ch * m) if res in cfg.attn_res else nn.Identity())
                cur = ch * m
                skip_ch.append(cur)
            if li != L - 1:
                level.resample = nn.Conv2d(cur, cur, 3, stride=2, padding=1)
                skip_ch.append(cur)
                res //= 2
            self.down.append(level)

        self.mid1 = ResBlock(cur, cur, emb_dim, cfg.dropout)
        self.mid_attn = AttnBlock(cur)
        self.mid2 = ResBlock(cur, cur, emb_dim, cfg.dropout)

        # Decoder: mirror of the encoder, consuming skips in reverse.
        self.up = nn.ModuleList()
        res = cfg.img_size // (2 ** (L - 1))
        for li in reversed(range(L)):
            m = cfg.ch_mult[li]
            level = Level()
            for _ in range(cfg.num_res + 1):
                s = skip_ch.pop()
                level.blocks.append(ResBlock(cur + s, ch * m, emb_dim, cfg.dropout))
                level.attns.append(AttnBlock(ch * m) if res in cfg.attn_res else nn.Identity())
                cur = ch * m
            if li != 0:
                level.resample = nn.Conv2d(cur, cur, 3, padding=1)
                res *= 2
            self.up.append(level)
        assert not skip_ch, "skip bookkeeping mismatch"

        self.out_norm = norm(cur)
        self.conv_out = nn.Conv2d(cur, cfg.in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t, y):
        cond = self.cond_proj(y) if self.cfg.cond_dim > 0 else self.class_emb(y)
        emb = self.time_mlp(timestep_embedding(t, self.ch)) + cond
        h = self.conv_in(x)
        hs = [h]
        for level in self.down:
            for block, attn in zip(level.blocks, level.attns):
                h = attn(block(h, emb))
                hs.append(h)
            if level.resample is not None:
                h = level.resample(h)
                hs.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for level in self.up:
            for block, attn in zip(level.blocks, level.attns):
                h = attn(block(torch.cat([h, hs.pop()], dim=1), emb))
            if level.resample is not None:
                h = level.resample(F.interpolate(h, scale_factor=2, mode="nearest"))

        return self.conv_out(F.silu(self.out_norm(h)))
