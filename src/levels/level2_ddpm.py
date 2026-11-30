"""Niveau 2 : petit DDPM conditionnel par classe, avec guidance sans classifieur (CFG).

- Réseau : petit U-Net (28 -> 14 -> 7), embedding sinusoïdal du temps et embedding de classe.
  La classe « nulle » (indice NUM_CLASSES) remplace l'étiquette avec probabilité p_uncond=0.1 à l'entraînement :
  un seul réseau apprend à la fois eps(x, t, y) et eps(x, t, ∅).
- Perte : MSE entre le bruit vrai et le bruit prédit (écrite à la main).
- Moyenne exponentielle des poids (EMA, 0.999) utilisée pour générer.
- Planning de bruit et échantillonneur : src/diffusion.py (écrits à la main).
- Guidance (Ho & Salimans 2022) : eps = (1 + w) eps(x, t, y) - w eps(x, t, ∅) ; w=0 -> conditionnel pur.

Variantes à comparer (une seule chose change à la fois, même checkpoint) :
  python generate.py --level 2 --variant ddpm1000 --opt sampler=ddpm --opt steps=1000
  python generate.py --level 2 --variant ddim10   --opt steps=10
  python generate.py --level 2 --variant w0       --opt w=0
La variante « base » = DDIM 50 pas, w=2.
"""
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES
from src import diffusion
from src.monitor import EpochMonitor

T = 1000
NULL_CLASS = NUM_CLASSES
BATCH_SIZE = 64   # sur CPU : ~0,17 s/pas -> ~9 000 pas en 25 min (contre ~4 000 avec un batch de 128)


def timestep_embedding(t, dim: int):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, c_emb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(c_emb, c_out)
        self.n2, self.c2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """chs = (canaux à 28x28, à 14x14, à 7x7). Les blocs à 28x28 coûtent le plus cher sur CPU."""

    def __init__(self, chs=(16, 32, 64), emb: int = 128, n_classes: int = NUM_CLASSES):
        super().__init__()
        c1, c2, c3 = chs
        self.t_dim = 64
        self.t_mlp = nn.Sequential(nn.Linear(self.t_dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.c_emb = nn.Embedding(n_classes + 1, emb)              # +1 : classe nulle pour la CFG
        self.inp = nn.Conv2d(1, c1, 3, padding=1)
        self.rb1 = ResBlock(c1, c1, emb)                            # 28x28
        self.down1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)      # 14x14
        self.rb2 = ResBlock(c1, c2, emb)
        self.down2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)      # 7x7
        self.mid1 = ResBlock(c2, c3, emb)
        self.mid2 = ResBlock(c3, c3, emb)
        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.rb_up2 = ResBlock(2 * c2, c2, emb)                     # 14x14
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.rb_up1 = ResBlock(2 * c1, c1, emb)                     # 28x28
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, 1, 3, padding=1))

    def forward(self, x, t, y):
        e = self.t_mlp(timestep_embedding(t, self.t_dim)) + self.c_emb(y)
        h1 = self.rb1(self.inp(x), e)
        h2 = self.rb2(self.down1(h1), e)
        m = self.mid2(self.mid1(self.down2(h2), e), e)
        u = self.up2(F.interpolate(m, scale_factor=2, mode="nearest"))
        u = self.rb_up2(torch.cat([u, h2], 1), e)
        u = self.up1(F.interpolate(u, scale_factor=2, mode="nearest"))
        u = self.rb_up1(torch.cat([u, h1], 1), e)
        return self.out(u)


class CondDDPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = UNet()
        self.ema = copy.deepcopy(self.net).requires_grad_(False)
        self.register_buffer("alpha_bar", diffusion.make_schedule(T, "linear"))

    @torch.no_grad()
    def update_ema(self, decay: float):
        for pe, p in zip(self.ema.parameters(), self.net.parameters()):
            pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


def cfg_eps(net, x, t, y, w: float):
    """eps guidé = (1 + w) eps(x, t, y) - w eps(x, t, ∅), en un seul passage (batch doublé)."""
    if w == 0:
        return net(x, t, y)
    eps_c, eps_u = net(torch.cat([x, x]), torch.cat([t, t]),
                       torch.cat([y, torch.full_like(y, NULL_CLASS)])).chunk(2)
    return (1 + w) * eps_c - w * eps_u


def build():
    return CondDDPM()


def train(model, loader, budget_s, log=print, train_dir=None, max_epochs: int = 100, lr: float = 1e-3,
          p_uncond: float = 0.1, ema_decay: float = 0.999, schedule: str = "linear", **_):
    model.alpha_bar.copy_(diffusion.make_schedule(T, schedule).to(model.alpha_bar.device))
    opt = torch.optim.AdamW(model.net.parameters(), lr=lr)
    monitor = EpochMonitor(train_dir, per_class=20)
    t0, ep, stopped, step, row = time.time(), 0, False, 0, {}
    while ep < max_epochs and not stopped:
        model.net.train()
        tot, n = 0.0, 0
        for x, y in loader:
            x0 = x * 2 - 1
            t = torch.randint(0, T, (len(x),), device=x.device)
            noise = torch.randn_like(x0)
            xt = diffusion.q_sample(x0, t, noise, model.alpha_bar)
            y = torch.where(torch.rand(len(y), device=y.device) < p_uncond, torch.full_like(y, NULL_CLASS), y)
            loss = ((model.net(xt, t, y) - noise) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            model.update_ema(min(ema_decay, (1 + step) / (10 + step)))   # EMA avec démarrage progressif
            tot += loss.item() * len(x)
            n += len(x)
            if time.time() - t0 > budget_s:
                stopped = True
                break
        ep += 1
        row = monitor(ep, lambda lab, gens: generate(model, lab, gens, steps=20),
                      loss=tot / n, steps=step, time_s=time.time() - t0)
        judge_txt = (f"  juge={row['judge_acc']:.3f}  entropie={row['pred_entropy']:.3f}  div={row['diversity']:.1f}"
                     if "judge_acc" in row else "")
        log(f"epoch {ep}  loss={tot / n:.4f}  pas={step}{judge_txt}  ({time.time() - t0:.0f}s)")
    if stopped:
        log(f"Budget de temps atteint ({budget_s:.0f}s) : arrêt en cours d'epoch {ep}.")
    return {"epochs": ep, **{k: v for k, v in row.items() if k not in ("epoch", "time_s")}}


@torch.no_grad()
def generate(model, labels, gens, sampler: str = "ddim", steps: int = 50, w: float = 2.0, **opts):
    model.ema.eval()
    eta = {"ddim": 0.0, "ddpm": 1.0}[sampler]
    x = diffusion.sample(lambda x, t: cfg_eps(model.ema, x, t, labels, w),
                         (1, 28, 28), gens, model.alpha_bar, steps=steps, eta=eta)
    return (x + 1) / 2
