"""Text-to-audio on synthetic tones.

A clip is a 0.5 s tone at 8 kHz. Two properties are set by the caption:
  pitch:   low (220 Hz) or high (880 Hz)
  timbre:  pure (sine) or buzzy (sine with odd harmonics, a square-like sound)
Caption: "a <pitch> <timbre> tone", e.g. "a high buzzy tone".

Audio is modelled as a log-magnitude spectrogram (64 frequency bins x 64 time
frames), which is an image, so the same U-Net as the image and video models
applies. Waveforms are recovered with Griffin-Lim phase reconstruction.

Generated audio is scored by reading the pitch (dominant frequency) and the
timbre (energy at the third harmonic relative to the fundamental) back out of
the waveform.
"""
import numpy as np
import torch

from diffusion.text_video import TextEncoder
from diffusion.unet import UNet, UNetConfig

SR = 8000
N_SAMPLES = 4096
N_FFT = 128
HOP = 64
BINS = 64          # frequency bins kept (of 65)
FRAMES = 64        # time frames kept (of 65)
PITCH_HZ = {"low": 220.0, "high": 880.0}
TIMBRES = ["pure", "buzzy"]
DB_MIN, DB_MAX = -80.0, 30.0
WIN = torch.hann_window(N_FFT)

WORDS = ["<pad>", "<unk>", "a", "tone", "low", "high", "pure", "buzzy"]
WORD2ID = {w: i for i, w in enumerate(WORDS)}
MAX_LEN = 5
PAD = 0


def caption(pitch, timbre):
    return f"a {pitch} {timbre} tone"


def tokenize(text):
    ids = [WORD2ID.get(w, 1) for w in text.lower().split()][:MAX_LEN]
    return ids + [PAD] * (MAX_LEN - len(ids))


def synth(pitch, timbre, rng):
    t = np.arange(N_SAMPLES) / SR
    f0 = PITCH_HZ[pitch] * rng.uniform(0.99, 1.01)  # slight detuning for variety
    if timbre == "pure":
        x = np.sin(2 * np.pi * f0 * t)
    else:  # odd harmonics, like a square wave
        x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 3, 5))
    x = x / np.max(np.abs(x)) * rng.uniform(0.5, 0.9)
    return (x + rng.normal(0, 0.005, N_SAMPLES)).astype(np.float32)


def spec_from_wave(x):
    """Waveform (N_SAMPLES,) -> spectrogram image (BINS, FRAMES) in [-1, 1]."""
    s = torch.stft(torch.from_numpy(np.asarray(x, np.float32)), N_FFT, hop_length=HOP,
                   window=WIN, center=True, return_complex=True).abs()
    s = s[:BINS, :FRAMES]
    db = 20 * torch.log10(s + 1e-5)
    return ((db.clamp(DB_MIN, DB_MAX) - DB_MIN) / (DB_MAX - DB_MIN) * 2 - 1).numpy()


def griffin_lim(img, iters=32, seed=0):
    """Spectrogram image in [-1, 1] (BINS, FRAMES) -> waveform (N_SAMPLES,) in [-1, 1]."""
    g = torch.Generator().manual_seed(seed)
    db = (torch.as_tensor(img, dtype=torch.float32) + 1) / 2 * (DB_MAX - DB_MIN) + DB_MIN
    mag = 10 ** (db / 20)
    # pad to the 65 bins and 65 frames that torch.stft/istft expect
    mag = torch.nn.functional.pad(mag, (0, 1, 0, 1))
    mag[:, -1] = mag[:, -2]
    mag[-1, :] = 0
    angles = torch.rand(mag.shape, generator=g) * 2 * np.pi
    for _ in range(iters):
        x = torch.istft(mag * torch.exp(1j * angles), N_FFT, hop_length=HOP, window=WIN,
                        length=N_SAMPLES, center=True)
        angles = torch.angle(torch.stft(x, N_FFT, hop_length=HOP, window=WIN, center=True,
                                        return_complex=True))
    x = torch.istft(mag * torch.exp(1j * angles), N_FFT, hop_length=HOP, window=WIN,
                    length=N_SAMPLES, center=True)
    x = x / (x.abs().max() + 1e-8) * 0.9
    return x.numpy()


def make_dataset(n, seed=0):
    rng = np.random.default_rng(seed)
    images = np.zeros((n, BINS, FRAMES, 1), np.uint8)
    tokens = np.zeros((n, MAX_LEN), np.int64)
    labels = []
    for i in range(n):
        p = list(PITCH_HZ)[rng.integers(len(PITCH_HZ))]
        k = TIMBRES[rng.integers(len(TIMBRES))]
        spec = spec_from_wave(synth(p, k, rng))
        images[i, :, :, 0] = np.round((spec + 1) * 127.5).astype(np.uint8)
        tokens[i] = tokenize(caption(p, k))
        labels.append((p, k))
    return images, tokens, labels


def parse_wave(x):
    """Returns (pitch, timbre) read back from a waveform."""
    x = np.asarray(x, np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=1 << 16))
    freqs = np.fft.rfftfreq(1 << 16, 1 / SR)
    spec[freqs < 100] = 0
    f_peak = freqs[np.argmax(spec)]
    pitch = "low" if f_peak < 550 else "high"
    f0 = PITCH_HZ[pitch]

    def band_power(f):  # peak power within +-5% of f (tones are detuned slightly)
        m = (freqs > f * 0.95) & (freqs < f * 1.05)
        return spec[m].max() ** 2

    ratio = band_power(3 * f0) / (band_power(f0) + 1e-12)
    timbre = "buzzy" if ratio > 0.04 else "pure"  # buzzy: 3rd harmonic has power ~1/9 of fundamental
    return pitch, timbre


def score_waves(waves, prompts):
    n = len(prompts)
    hits = {"pitch": 0, "timbre": 0, "all": 0}
    for w, (p, k) in zip(waves, prompts):
        pp, pk = parse_wave(w)
        hits["pitch"] += pp == p
        hits["timbre"] += pk == k
        hits["all"] += (pp == p) and (pk == k)
    return {k: v / n for k, v in hits.items()}


class CaptionAudioModel(torch.nn.Module):
    """Text encoder + U-Net over spectrogram images."""

    def __init__(self, cfg: UNetConfig):
        super().__init__()
        assert cfg.cond_dim > 0
        self.cfg = cfg
        self.text = TextEncoder(len(WORDS), cfg.cond_dim)
        self.unet = UNet(cfg)

    def forward(self, x, t, tokens):
        return self.unet(x, t, self.text(tokens))


def audio_config(ch=32, ch_mult=(1, 2, 2), num_res=2, attn_res=(16,), dropout=0.1, cond_dim=128):
    return UNetConfig(img_size=BINS, in_ch=1, ch=ch, ch_mult=tuple(ch_mult), num_res=num_res,
                      attn_res=tuple(attn_res), dropout=dropout, num_classes=4, cond_dim=cond_dim)
