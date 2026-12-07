"""Gaussian denoising diffusion (DDPM training objective, DDIM sampling).

Training: pick a random timestep t, noise the image to x_t, and train the model
to predict the noise (the epsilon-prediction loss from Ho et al., 2020).

Sampling: DDIM (Song et al., 2020) with a configurable number of steps, plus
classifier-free guidance: eps = eps_uncond + s * (eps_cond - eps_uncond).
"""
import math

import torch


def cosine_alpha_bar(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(min=1e-5, max=1.0)


def make_alpha_bar(T, schedule):
    if schedule == "cosine":
        return cosine_alpha_bar(T)[1:].float()
    if schedule == "linear":
        betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        return torch.cumprod(1 - betas, dim=0).float()
    raise ValueError(f"unknown schedule {schedule!r}")


class Diffusion:
    def __init__(self, T=1000, schedule="cosine", device="cpu"):
        self.T = T
        self.schedule = schedule
        self.alpha_bar = make_alpha_bar(T, schedule).to(device)
        self.sqrt_ab = self.alpha_bar.sqrt()
        self.sqrt_1mab = (1 - self.alpha_bar).sqrt()
        self.device = device

    def q_sample(self, x0, t, noise):
        a = self.sqrt_ab[t][:, None, None, None]
        b = self.sqrt_1mab[t][:, None, None, None]
        return a * x0 + b * noise

    def loss(self, model, x0, y, min_snr_gamma=0.0):
        """Mean squared error between the true and predicted noise.

        min_snr_gamma > 0 turns on min-SNR weighting (Hang et al. 2023): each sample's
        error is weighted by min(SNR, gamma) / SNR, which stops low-noise steps from
        dominating the gradient.
        """
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t, y)
        err = ((pred.float() - noise.float()) ** 2).flatten(1).mean(1)
        if min_snr_gamma > 0:
            ab = self.alpha_bar[t]
            snr = ab / (1 - ab).clamp(min=1e-8)
            err = err * (snr.clamp(max=min_snr_gamma) / snr.clamp(min=1e-8))
        return err.mean()

    @torch.no_grad()
    def sample(self, model, y, shape, steps=50, eta=0.0, guidance=1.5, generator=None):
        """DDIM sampling. y: (B,) class labels. Use model.cfg.num_classes for the null label."""
        device = self.device
        null = model.cfg.num_classes
        x = torch.randn(shape, device=device, generator=generator)
        ts = torch.linspace(self.T - 1, 0, steps, device=device).round().long()
        y_null = torch.full_like(y, null)
        use_cfg = guidance != 1.0

        for i, t_cur in enumerate(ts):
            t_prev = ts[i + 1] if i + 1 < len(ts) else None
            tb = t_cur.expand(shape[0])
            if use_cfg:
                eps_c, eps_u = model(torch.cat([x, x]), torch.cat([tb, tb]),
                                     torch.cat([y, y_null])).float().chunk(2)
                eps = eps_u + guidance * (eps_c - eps_u)
            else:
                eps = model(x, tb, y).float()

            ab_t = self.alpha_bar[t_cur]
            ab_prev = self.alpha_bar[t_prev] if t_prev is not None else torch.tensor(1.0, device=device)
            x0 = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
            x0 = x0.clamp(-1, 1)
            # Re-derive the noise direction from the clipped x0 (stable at low t).
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()

            sigma = eta * torch.sqrt((1 - ab_prev) / (1 - ab_t)) * torch.sqrt(1 - ab_t / ab_prev)
            dir_xt = torch.sqrt(torch.clamp(1 - ab_prev - sigma ** 2, min=0)) * eps
            noise = torch.randn(shape, device=device, generator=generator) if eta > 0 else 0.0
            x = ab_prev.sqrt() * x0 + dir_xt + sigma * noise
        return x.clamp(-1, 1)
