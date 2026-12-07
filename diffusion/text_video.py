"""Text-to-video on a small synthetic vocabulary.

A clip shows one coloured shape (circle, square or triangle) moving in one
direction (left, right, up or down) across 8 frames of 32x32 RGB. The caption
is "a <color> <shape> moving <direction>". The text encoder turns the caption
into a vector that conditions the same U-Net used for images and video.

Because every clip is generated from its caption, we can score samples
objectively: parse colour, shape and direction back out of a generated clip
and compare them with the prompt (see parse_clip and score_clips).

Extending the vocabulary later means adding words to COLORS, SHAPES or
DIRECTIONS, and rendering new clips.
"""
import numpy as np
import torch
import torch.nn as nn

from diffusion.unet import UNet, UNetConfig

SIZE = 32
FRAMES = 8
CHANNELS = 3
MAX_LEN = 8
PAD = 0
RADIUS = 4          # half-size of the shape
SPEED = 2           # pixels per frame
MARGIN = RADIUS + 1

COLORS = {"red": (255, 40, 40), "green": (40, 220, 60), "blue": (50, 110, 255), "yellow": (255, 230, 40)}
SHAPES = ["circle", "square", "triangle"]
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}

WORDS = ["<pad>", "<unk>", "a", "moving"] + list(COLORS) + SHAPES + list(DIRECTIONS)
WORD2ID = {w: i for i, w in enumerate(WORDS)}


def caption(color, shape, direction):
    return f"a {color} {shape} moving {direction}"


def tokenize(text):
    ids = [WORD2ID.get(w, 1) for w in text.lower().split()][:MAX_LEN]
    return ids + [PAD] * (MAX_LEN - len(ids))


def _mask(shape, cx, cy):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    if shape == "circle":
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= RADIUS * RADIUS
    if shape == "square":
        return (np.abs(xx - cx) <= RADIUS) & (np.abs(yy - cy) <= RADIUS)
    if shape == "triangle":  # point up
        top = cy - RADIUS
        k = (yy - top) / (2 * RADIUS)
        return (yy >= top) & (yy <= cy + RADIUS) & (np.abs(xx - cx) <= k * RADIUS)
    raise ValueError(shape)


def _start_range(v):
    """Centre range at frame 0 so the shape stays on the canvas for every frame."""
    span = SPEED * (FRAMES - 1)
    if v > 0:
        return MARGIN, SIZE - 1 - MARGIN - span
    if v < 0:
        return MARGIN + span, SIZE - 1 - MARGIN
    return MARGIN, SIZE - 1 - MARGIN


def render_clip(color, shape, direction, rng):
    """Returns (FRAMES, SIZE, SIZE, 3) uint8."""
    dx, dy = DIRECTIONS[direction]
    vx, vy = dx * SPEED, dy * SPEED
    lo, hi = _start_range(vx)
    cx0 = rng.integers(lo, hi + 1)
    lo, hi = _start_range(vy)
    cy0 = rng.integers(lo, hi + 1)
    rgb = np.array(COLORS[color], np.uint8)
    frames = np.zeros((FRAMES, SIZE, SIZE, CHANNELS), np.uint8)
    for t in range(FRAMES):
        frames[t][_mask(shape, cx0 + vx * t, cy0 + vy * t)] = rgb
    return frames


def make_dataset(n, seed=0):
    """Returns images (n, SIZE, SIZE, FRAMES*3) uint8 channel-stacked, and tokens (n, MAX_LEN) int64."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n, SIZE, SIZE, FRAMES * CHANNELS), np.uint8)
    tokens = np.zeros((n, MAX_LEN), np.int64)
    colors, shapes, dirs = list(COLORS), SHAPES, list(DIRECTIONS)
    for i in range(n):
        c = colors[rng.integers(len(colors))]
        s = shapes[rng.integers(len(shapes))]
        d = dirs[rng.integers(len(dirs))]
        clip = render_clip(c, s, d, rng)                       # (T, H, W, 3)
        images[i] = clip.transpose(1, 2, 0, 3).reshape(SIZE, SIZE, FRAMES * CHANNELS)
        tokens[i] = tokenize(caption(c, s, d))
    return images, tokens


# ----- scoring: read colour, shape and direction back out of a clip -----

def _colored(frame):
    f = frame.astype(np.int32)
    return (f.max(-1) - f.min(-1)) > 60  # saturated pixels


def _reference_fill():
    """Fill ratio (object pixels / bounding box) for each shape, from clean renders."""
    fills = {}
    for s in SHAPES:
        m = _mask(s, SIZE // 2, SIZE // 2)
        ys, xs = np.where(m)
        fills[s] = m.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    return fills


_FILL_REF = _reference_fill()
_COLOR_REF = {k: np.array(v, np.float32) for k, v in COLORS.items()}


def parse_clip(clip):
    """clip: (FRAMES, SIZE, SIZE, 3) uint8 (or float in [0, 255]). Returns (color, shape, direction) or None parts."""
    clip = np.asarray(clip, np.float32)
    masks = [_colored(f) for f in clip]
    first = masks[0] if masks[0].sum() > 0 else masks[-1]

    # colour: mean colour of saturated pixels over all frames, nearest palette entry
    pix = clip[np.stack(masks)]
    color = None
    if len(pix):
        mean = pix.mean(0)
        color = min(_COLOR_REF, key=lambda k: np.linalg.norm(_COLOR_REF[k] - mean))

    # shape: fill ratio of the first frame's object, nearest reference fill
    shape = None
    ys, xs = np.where(first)
    if len(ys):
        fill = first.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
        shape = min(_FILL_REF, key=lambda k: abs(_FILL_REF[k] - fill))

    # direction: centroid displacement from first to last frame
    direction = None
    c0 = _centroid(masks[0])
    c1 = _centroid(masks[-1])
    if c0 is not None and c1 is not None:
        dx, dy = c1[0] - c0[0], c1[1] - c0[1]
        if abs(dx) >= abs(dy):
            direction = "right" if dx > 0 else "left" if dx < 0 else None
        else:
            direction = "down" if dy > 0 else "up"
    return color, shape, direction


def _centroid(mask):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    return xs.mean(), ys.mean()


def score_clips(clips, prompts):
    """clips: (N, FRAMES, SIZE, SIZE, 3). prompts: list of (color, shape, direction).
    Returns a dict of match rates for each attribute and for all three together."""
    n = len(prompts)
    hits = {"color": 0, "shape": 0, "direction": 0, "all": 0}
    for clip, (c, s, d) in zip(clips, prompts):
        pc, ps, pd = parse_clip(clip)
        ok = (pc == c, ps == s, pd == d)
        hits["color"] += ok[0]
        hits["shape"] += ok[1]
        hits["direction"] += ok[2]
        hits["all"] += all(ok)
    return {k: v / n for k, v in hits.items()}


# ----- model -----

class TextEncoder(nn.Module):
    """Sums word embeddings (padding ignored), then an MLP. Output size = cond_dim."""

    def __init__(self, vocab, cond_dim, dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.mlp = nn.Sequential(nn.Linear(dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

    def forward(self, tokens):
        mask = (tokens != PAD).float().unsqueeze(-1)
        h = (self.emb(tokens) * mask).sum(1)
        return self.mlp(h)


class CaptionVideoModel(nn.Module):
    """Text encoder + U-Net. Takes caption tokens in place of a class label."""

    def __init__(self, cfg: UNetConfig):
        super().__init__()
        assert cfg.cond_dim > 0
        self.cfg = cfg
        self.text = TextEncoder(len(WORDS), cfg.cond_dim)
        self.unet = UNet(cfg)

    def forward(self, x, t, tokens):
        return self.unet(x, t, self.text(tokens))


def video_config(ch=32, ch_mult=(1, 2, 2), num_res=2, attn_res=(16,), dropout=0.1, cond_dim=128):
    return UNetConfig(img_size=SIZE, in_ch=FRAMES * CHANNELS, ch=ch, ch_mult=tuple(ch_mult),
                      num_res=num_res, attn_res=tuple(attn_res), dropout=dropout,
                      num_classes=len(COLORS) * len(SHAPES) * len(DIRECTIONS), cond_dim=cond_dim)
