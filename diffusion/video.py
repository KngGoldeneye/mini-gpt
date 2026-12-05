"""Helpers for video clips stored as channel-stacked images.

A clip of T grayscale frames at H x W is stored as one (T, H, W) tensor and is
fed to the same 2-D U-Net as an image with T input channels. The model sees
all frames at once, so it learns motion from the frame-to-frame structure,
but its architecture has no explicit temporal layers (see diffusion/README.md).
"""
import torch
import torchvision.utils as vutils
from PIL import Image


def split_frames(x, frames):
    """(B, frames*C, H, W) -> (B*frames, C, H, W), clip-major order."""
    b, fc, h, w = x.shape
    c = fc // frames
    return x.reshape(b, frames, c, h, w).reshape(b * frames, c, h, w)


def save_grid(x01, path, frames=1, nrow=8):
    """Save a grid of images in [0, 1]. With frames > 1 each row is one clip."""
    if frames == 1:
        vutils.save_image(x01, path, nrow=nrow)
    else:
        vutils.save_image(split_frames(x01, frames), path, nrow=frames)


def save_gif(clip01, path, fps=8):
    """clip01: (T, C, H, W) in [0, 1] with C == 1 or 3. Writes an animated GIF."""
    frames = []
    for f in clip01.detach().cpu().clamp(0, 1):
        arr = (f * 255).round().byte().permute(1, 2, 0).numpy()
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        frames.append(Image.fromarray(arr))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
