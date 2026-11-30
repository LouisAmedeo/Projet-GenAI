"""Diffusion écrite à la main (composant « sans framework ») : planning de bruit, bruitage q(x_t | x_0),
et un échantillonneur DDIM généralisé qui couvre aussi DDPM.

Partagé par le niveau 2 (pixels) et le niveau 3 (latents du VAE).

Rappels (Ho et al. 2020 ; Song et al. 2021) :
  alpha_bar_t = prod_{s<=t} (1 - beta_s)
  x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
  Pas DDIM de t vers t' < t :
    x0_hat = (x_t - sqrt(1 - ab_t) eps_hat) / sqrt(ab_t)
    sigma  = eta * sqrt((1 - ab_t') / (1 - ab_t)) * sqrt(1 - ab_t / ab_t')
    x_t'   = sqrt(ab_t') x0_hat + sqrt(1 - ab_t' - sigma^2) eps_hat + sigma z
  eta = 0 : DDIM (déterministe). eta = 1 : DDPM ancestral (sur T pas, c'est exactement le DDPM d'origine).
"""
import math

import torch

from src.utils import randn_per_sample


def make_schedule(T: int = 1000, kind: str = "linear") -> torch.Tensor:
    """Renvoie alpha_bar (T,)."""
    if kind == "linear":
        betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        return torch.cumprod(1 - betas, 0).float()
    if kind == "cosine":                                   # Nichol & Dhariwal 2021
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        ab = f / f[0]
        betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        return torch.cumprod(1 - betas, 0).float()
    raise ValueError(kind)


def q_sample(x0, t, noise, alpha_bar):
    """Bruitage direct : x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) noise."""
    ab = alpha_bar[t].view(-1, *([1] * (x0.dim() - 1)))
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


def timestep_sequence(T: int, steps: int) -> list[int]:
    """steps pas régulièrement espacés de T-1 à 0 (ordre décroissant)."""
    return sorted({int(round(v)) for v in torch.linspace(T - 1, 0, steps).tolist()}, reverse=True)


@torch.no_grad()
def sample(eps_fn, shape, gens, alpha_bar, steps: int = 50, eta: float = 0.0, clip_x0: float | None = 1.0):
    """eps_fn(x_t, t_batch) -> bruit prédit. `gens` : un générateur par image (bruit initial ET bruit de chaque pas)."""
    T = len(alpha_bar)
    x = randn_per_sample(gens, shape)
    ts = timestep_sequence(T, steps)
    for i, t in enumerate(ts):
        ab_t = alpha_bar[t]
        ab_prev = alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=x.device)
        eps = eps_fn(x, torch.full((len(x),), t, dtype=torch.long, device=x.device))
        x0 = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
        if clip_x0 is not None:
            x0 = x0.clamp(-clip_x0, clip_x0)
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()          # eps cohérent avec x0 écrêté
        sigma = eta * ((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev)).clamp(min=0).sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and i + 1 < len(ts):
            x = x + sigma * randn_per_sample(gens, shape)
    return x
