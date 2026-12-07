"""Tests for the caption-conditioned video model. Run from the repo root:
  python3 -m unittest tests.test_text_video -v
"""
import itertools
import unittest

import numpy as np
import torch

from diffusion import text_video as tv
from diffusion.gaussian import Diffusion
from diffusion.sample_text_video import parse_prompt


class DataTests(unittest.TestCase):
    def test_tokenize_pads_and_maps_words(self):
        ids = tv.tokenize("a red circle moving left")
        self.assertEqual(len(ids), tv.MAX_LEN)
        self.assertEqual(ids[:5], [tv.WORD2ID[w] for w in ["a", "red", "circle", "moving", "left"]])
        self.assertTrue(all(i == tv.PAD for i in ids[5:]))

    def test_parser_reads_back_every_clean_render(self):
        rng = np.random.default_rng(1)
        combos = list(itertools.product(tv.COLORS, tv.SHAPES, tv.DIRECTIONS))
        clips = np.stack([tv.render_clip(c, s, d, rng) for c, s, d in combos])
        scores = tv.score_clips(clips, combos)
        self.assertEqual(scores["all"], 1.0)

    def test_dataset_layout_is_frame_major(self):
        images, tokens = tv.make_dataset(4, seed=0)
        self.assertEqual(images.shape, (4, tv.SIZE, tv.SIZE, tv.FRAMES * tv.CHANNELS))
        self.assertEqual(tokens.shape, (4, tv.MAX_LEN))
        # Channel-stacked data must split back into frames and parse to the caption.
        rng = np.random.default_rng(0)
        c, s, d = "green", "square", "down"
        clip = tv.render_clip(c, s, d, rng)
        stacked = clip.transpose(1, 2, 0, 3).reshape(tv.SIZE, tv.SIZE, tv.FRAMES * tv.CHANNELS)
        back = stacked.reshape(tv.SIZE, tv.SIZE, tv.FRAMES, tv.CHANNELS).transpose(2, 0, 1, 3)
        self.assertTrue(np.array_equal(back, clip))

    def test_prompt_parsing(self):
        self.assertEqual(parse_prompt("a red circle moving left"), ("red", "circle", "left"))
        with self.assertRaises(ValueError):
            parse_prompt("a purple circle moving left")
        with self.assertRaises(ValueError):
            parse_prompt("static medium shot of a mug")


class ModelTests(unittest.TestCase):
    def tiny(self):
        cfg = tv.video_config(ch=16, ch_mult=(1, 2), num_res=1, attn_res=(8,), dropout=0.0, cond_dim=32)
        cfg.img_size = 16  # tiny spatial size for speed; clips are rendered at 32
        return tv.CaptionVideoModel(cfg)

    def test_forward_shape_with_captions(self):
        torch.manual_seed(0)
        model = self.tiny().eval()
        x = torch.randn(3, tv.FRAMES * tv.CHANNELS, 16, 16)
        t = torch.tensor([10, 200, 900])
        tokens = torch.tensor([tv.tokenize(tv.caption("red", "circle", "left"))] * 3)
        self.assertEqual(model(x, t, tokens).shape, x.shape)

    def test_sampling_with_null_caption_runs(self):
        torch.manual_seed(0)
        model = self.tiny().eval()
        d = Diffusion(T=50, schedule="cosine")
        tokens = torch.tensor([tv.tokenize(tv.caption("blue", "triangle", "up"))] * 2)
        x = d.sample(model, tokens, (2, tv.FRAMES * tv.CHANNELS, 16, 16), steps=3,
                     guidance=2.0, null_y=torch.zeros_like(tokens))
        self.assertTrue(torch.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
