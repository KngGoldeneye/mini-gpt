"""Tests for the image and video diffusion code. Run from the repo root:
  python -m unittest tests.test_diffusion -v
Runs on CPU in a few seconds using a tiny network.
"""
import unittest

import numpy as np
import torch

from diffusion.gaussian import Diffusion, make_alpha_bar
from diffusion.prepare_video import make_clips
from diffusion.unet import UNet, UNetConfig
from diffusion.video import split_frames


def tiny_cfg(**kw):
    base = dict(img_size=16, in_ch=3, ch=16, ch_mult=(1, 2), num_res=1,
                attn_res=(8,), dropout=0.0, num_classes=4)
    base.update(kw)
    return UNetConfig(**base)


class UNetTests(unittest.TestCase):
    def test_forward_shape(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        net = UNet(cfg)
        x = torch.randn(3, 3, 16, 16)
        t = torch.randint(0, 1000, (3,))
        y = torch.tensor([0, 1, 4])  # 4 == null label
        out = net(x, t, y)
        self.assertEqual(out.shape, (3, 3, 16, 16))

    def test_three_levels_and_odd_attention(self):
        torch.manual_seed(0)
        cfg = tiny_cfg(img_size=32, ch_mult=(1, 2, 2), attn_res=(16,))
        net = UNet(cfg)
        out = net(torch.randn(2, 3, 32, 32), torch.tensor([5, 500]), torch.tensor([1, 4]))
        self.assertEqual(out.shape, (2, 3, 32, 32))

    def test_output_starts_at_zero(self):
        # Zero-initialised output layer: a fresh model predicts no noise.
        torch.manual_seed(0)
        net = UNet(tiny_cfg())
        out = net(torch.randn(2, 3, 16, 16), torch.tensor([10, 20]), torch.tensor([0, 1]))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out)))

    def test_config_roundtrip(self):
        cfg = tiny_cfg()
        self.assertEqual(UNetConfig.from_dict(cfg.to_dict()), cfg)


class DiffusionTests(unittest.TestCase):
    def test_schedules_are_decreasing_in_unit_range(self):
        for sched in ("cosine", "linear"):
            ab = make_alpha_bar(1000, sched)
            self.assertEqual(ab.shape, (1000,))
            self.assertTrue(torch.all(ab[1:] <= ab[:-1] + 1e-6), sched)
            self.assertTrue(torch.all((ab > 0) & (ab <= 1)), sched)

    def test_q_sample_keeps_signal_at_t0(self):
        d = Diffusion(T=100, schedule="cosine")
        x0 = torch.randn(2, 3, 4, 4)
        noise = torch.randn_like(x0)
        xt = d.q_sample(x0, torch.zeros(2, dtype=torch.long), noise)
        self.assertLess((xt - x0).abs().max().item(), 0.2)

    def test_training_reduces_loss(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        net = UNet(cfg)
        d = Diffusion(T=100, schedule="cosine")
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        x = torch.rand(16, 3, 16, 16) * 2 - 1
        y = torch.randint(0, 4, (16,))
        first = None
        for i in range(40):
            loss = d.loss(net, x, y)
            if first is None:
                first = loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(loss.item(), first)

    def test_sampling_shape_and_range(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        net = UNet(cfg).eval()
        d = Diffusion(T=100, schedule="cosine")
        y = torch.tensor([0, 1, 2, 3])
        for guidance in (1.0, 2.0):
            x = d.sample(net, y, (4, 3, 16, 16), steps=5, guidance=guidance)
            self.assertEqual(x.shape, (4, 3, 16, 16))
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(x.min() >= -1 and x.max() <= 1)


class VideoTests(unittest.TestCase):
    def test_split_frames_is_clip_major(self):
        x = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2)  # B=2, T=3, C=1
        f = split_frames(x, 3)
        self.assertEqual(f.shape, (6, 1, 2, 2))
        self.assertTrue(torch.equal(f[0, 0], x[0, 0]))
        self.assertTrue(torch.equal(f[3, 0], x[1, 0]))

    def test_moving_digits_clips_move_and_are_labelled(self):
        digits = np.zeros((5, 20, 20), dtype=np.uint8)
        digits[:, 5:15, 5:15] = 255
        labels = np.arange(5)
        clips, y = make_clips(digits, labels, n=8, frames=4, seed=1)
        self.assertEqual(clips.shape, (8, 32, 32, 4))
        self.assertEqual(y.shape, (8,))
        self.assertTrue(clips.max() == 255 and clips.min() == 0)
        # The digit moves: consecutive frames differ for most clips.
        moved = [(clips[i, :, :, 0] != clips[i, :, :, 1]).any() for i in range(8)]
        self.assertTrue(sum(moved) >= 6)


if __name__ == "__main__":
    unittest.main()
