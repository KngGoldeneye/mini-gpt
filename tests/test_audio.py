"""Tests for the caption-conditioned audio model. Run from the repo root:
  python3 -m unittest tests.test_audio -v
"""
import itertools
import unittest

import numpy as np
import torch

from diffusion import audio as au
from diffusion.gaussian import Diffusion
from diffusion.sample_audio import parse_prompt


class AudioTests(unittest.TestCase):
    def test_tokenize(self):
        ids = au.tokenize("a low pure tone")
        self.assertEqual(len(ids), au.MAX_LEN)
        self.assertEqual(ids[:4], [au.WORD2ID[w] for w in ["a", "low", "pure", "tone"]])

    def test_parser_reads_back_synthetic_tones(self):
        rng = np.random.default_rng(0)
        combos = list(itertools.product(au.PITCH_HZ, au.TIMBRES))
        waves = [au.synth(p, k, rng) for p, k in combos * 5]
        self.assertEqual(au.score_waves(waves, combos * 5)["all"], 1.0)

    def test_spectrogram_roundtrip_keeps_pitch_and_timbre(self):
        rng = np.random.default_rng(1)
        combos = list(itertools.product(au.PITCH_HZ, au.TIMBRES))
        prompts = combos * 2
        recon = [au.griffin_lim(au.spec_from_wave(au.synth(p, k, rng)), iters=24) for p, k in prompts]
        self.assertGreaterEqual(au.score_waves(recon, prompts)["all"], 0.9)

    def test_dataset_shapes(self):
        images, tokens, labels = au.make_dataset(6, seed=0)
        self.assertEqual(images.shape, (6, au.BINS, au.FRAMES, 1))
        self.assertEqual(tokens.shape, (6, au.MAX_LEN))
        self.assertEqual(len(labels), 6)

    def test_prompt_parsing(self):
        self.assertEqual(parse_prompt("a high buzzy tone"), ("high", "buzzy"))
        with self.assertRaises(ValueError):
            parse_prompt("a loud drum")

    def test_model_forward_and_sampling(self):
        torch.manual_seed(0)
        cfg = au.audio_config(ch=16, ch_mult=(1, 2), num_res=1, attn_res=(16,), dropout=0.0, cond_dim=32)
        model = au.CaptionAudioModel(cfg).eval()
        tokens = torch.tensor([au.tokenize(au.caption("low", "buzzy"))] * 2)
        x = torch.randn(2, 1, au.BINS, au.FRAMES)
        self.assertEqual(model(x, torch.tensor([10, 500]), tokens).shape, x.shape)
        out = Diffusion(T=50).sample(model, tokens, x.shape, steps=3, guidance=2.0,
                                     null_y=torch.zeros_like(tokens))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
