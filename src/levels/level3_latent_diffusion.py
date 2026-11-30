"""Niveau 3 (extension) : diffusion latente dans l'espace du VAE du niveau 0.

- Le CVAE du niveau 0 (checkpoints/level0_base.pt) est chargé puis gelé.
- Tout le jeu d'entraînement est encodé une fois -> latents mu (16 dimensions), normalisés par dimension.
- Un petit MLP de débruitage conditionnel (temps + classe, classe nulle pour la CFG) apprend eps sur ces latents.
- On réutilise tels quels le planning de bruit et l'échantillonneur DDIM du niveau 2 (src/diffusion.py) :
  seul l'espace change (pixels 28x28 -> latents 16 dimensions).
- Génération : z_T ~ N(0, I) (une graine par image) -> DDIM -> dénormalisation -> décodeur du VAE.

Hypothèse à tester contre le niveau 2 : génération beaucoup plus rapide (MLP sur 16 dimensions au lieu d'un U-Net
sur 784 pixels) et images plus nettes que le VAE seul. La qualité reste toutefois limitée par le décodeur du VAE.
"""
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CKPT_DIR, NUM_CLASSES
from src import diffusion
from src.levels.level0_vae import CVAE, LATENT_DIM
from src.levels.level2_ddpm import NULL_CLASS, T, cfg_eps, timestep_embedding
from src.monitor import EpochMonitor

BATCH_SIZE = 256


class LatentDenoiser(nn.Module):
    def __init__(self, dim: int = LATENT_DIM, hid: int = 256, emb: int = 128, n_blocks: int = 3):
        super().__init__()
        self.t_dim = 64
        self.t_mlp = nn.Sequential(nn.Linear(self.t_dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.c_emb = nn.Embedding(NUM_CLASSES + 1, emb)
        self.inp = nn.Linear(dim, hid)
        self.blocks = nn.ModuleList(nn.ModuleDict({"emb": nn.Linear(emb, hid), "n": nn.LayerNorm(hid),
                                                   "fc1": nn.Linear(hid, hid), "fc2": nn.Linear(hid, hid)})
                                    for _ in range(n_blocks))
        self.out = nn.Sequential(nn.LayerNorm(hid), nn.SiLU(), nn.Linear(hid, dim))

    def forward(self, z, t, y):
        e = self.t_mlp(timestep_embedding(t, self.t_dim)) + self.c_emb(y)
        h = self.inp(z)
        for b in self.blocks:
            r = b["n"](h) + b["emb"](e)
            h = h + b["fc2"](F.silu(b["fc1"](F.silu(r))))
        return self.out(h)


class LatentDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.vae = CVAE().requires_grad_(False)
        self.net = LatentDenoiser()
        self.ema = copy.deepcopy(self.net).requires_grad_(False)
        self.register_buffer("alpha_bar", diffusion.make_schedule(T, "linear"))
        self.register_buffer("z_mean", torch.zeros(LATENT_DIM))
        self.register_buffer("z_std", torch.ones(LATENT_DIM))

    @torch.no_grad()
    def update_ema(self, decay: float):
        for pe, p in zip(self.ema.parameters(), self.net.parameters()):
            pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


def build():
    return LatentDiffusion()


@torch.no_grad()
def encode_dataset(vae, loader):
    zs, ys = [], []
    for x, y in loader:
        mu, _ = vae.encode(x, y)
        zs.append(mu)
        ys.append(y)
    return torch.cat(zs), torch.cat(ys)


def train(model, loader, budget_s, log=print, train_dir=None, max_epochs: int = 300, lr: float = 1e-3,
          p_uncond: float = 0.1, ema_decay: float = 0.999, vae_ckpt: str = "base", monitor_every: int = 20, **_):
    t0 = time.time()
    path = CKPT_DIR / f"level0_{vae_ckpt}.pt"
    if not path.exists():
        raise SystemExit(f"{path} absent : entraînez d'abord le niveau 0.")
    model.vae.load_state_dict(torch.load(path, map_location=model.z_mean.device))
    model.vae.eval()
    z, y = encode_dataset(model.vae, loader)
    model.z_mean.copy_(z.mean(0))
    model.z_std.copy_(z.std(0))
    z = (z - model.z_mean) / model.z_std
    log(f"{len(z)} latents encodés en {time.time() - t0:.0f}s")

    opt = torch.optim.AdamW(model.net.parameters(), lr=lr)
    monitor = EpochMonitor(train_dir, per_class=20)
    g = torch.Generator().manual_seed(0)
    ep, step, stopped, row = 0, 0, False, {}
    while ep < max_epochs and not stopped:
        model.net.train()
        perm = torch.randperm(len(z), generator=g).to(z.device)
        tot = 0.0
        for i in range(0, len(z), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            z0, yb = z[idx], y[idx]
            t = torch.randint(0, T, (len(z0),), device=z0.device)
            noise = torch.randn_like(z0)
            zt = diffusion.q_sample(z0, t, noise, model.alpha_bar)
            yb = torch.where(torch.rand(len(yb), device=yb.device) < p_uncond, torch.full_like(yb, NULL_CLASS), yb)
            loss = ((model.net(zt, t, yb) - noise) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            model.update_ema(min(ema_decay, (1 + step) / (10 + step)))
            tot += loss.item() * len(z0)
            if time.time() - t0 > budget_s:
                stopped = True
                break
        ep += 1
        if ep % monitor_every == 0 or stopped or ep == max_epochs:
            row = monitor(ep, lambda lab, gens: generate(model, lab, gens, steps=20),
                          loss=tot / len(z), steps=step, time_s=time.time() - t0)
            judge_txt = (f"  juge={row['judge_acc']:.3f}  entropie={row['pred_entropy']:.3f}  div={row['diversity']:.1f}"
                         if "judge_acc" in row else "")
            log(f"epoch {ep}  loss={tot / len(z):.4f}  pas={step}{judge_txt}  ({time.time() - t0:.0f}s)")
    if stopped:
        log(f"Budget de temps atteint ({budget_s:.0f}s) : arrêt en cours d'epoch {ep}.")
    return {"epochs": ep, **{k: v for k, v in row.items() if k not in ("epoch", "time_s")}}


@torch.no_grad()
def generate(model, labels, gens, sampler: str = "ddim", steps: int = 50, w: float = 2.0, **opts):
    model.ema.eval()
    model.vae.eval()
    eta = {"ddim": 0.0, "ddpm": 1.0}[sampler]
    z = diffusion.sample(lambda x, t: cfg_eps(model.ema, x, t, labels, w),
                         (LATENT_DIM,), gens, model.alpha_bar, steps=steps, eta=eta, clip_x0=None)
    return model.vae.decode(z * model.z_std + model.z_mean, labels)
