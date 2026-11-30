"""Niveau 0 : VAE conditionnel (CVAE), la référence.

La perte (reconstruction BCE + divergence KL) est écrite à la main, sans fonction de perte
du framework : c'est l'un des composants « sans framework » du projet.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES
from src.monitor import EpochMonitor
from src.utils import randn_per_sample

LATENT_DIM = 16


class CVAE(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.latent_dim, self.n_classes = latent_dim, n_classes
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),    # 14x14
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),   # 7x7
            nn.Flatten(),
        )
        self.enc_fc = nn.Linear(64 * 7 * 7 + n_classes, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim + n_classes, 256), nn.ReLU(),
            nn.Linear(256, 64 * 7 * 7), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),   # 14x14
            nn.ConvTranspose2d(32, 1, 4, 2, 1),               # 28x28, logits
        )

    def _onehot(self, y):
        return F.one_hot(y, self.n_classes).float()

    def encode(self, x, y):
        h = F.relu(self.enc_fc(torch.cat([self.enc(x), self._onehot(y)], 1)))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode_logits(self, z, y):
        h = self.dec_fc(torch.cat([z, self._onehot(y)], 1))
        return self.dec(h.view(-1, 64, 7, 7))

    def decode(self, z, y):
        return torch.sigmoid(self.decode_logits(z, y))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)   # reparamétrisation
        return self.decode_logits(z, y), mu, logvar


def vae_loss(logits, x, mu, logvar, beta: float = 1.0):
    """-ELBO par image, écrite à la main.
    Reconstruction : BCE sur les logits l, sous forme stable  max(l, 0) - l*x + log(1 + exp(-|l|)).
    KL(q(z|x,y) || N(0, I)) = -1/2 * somme(1 + logvar - mu^2 - exp(logvar))."""
    recon = (logits.clamp(min=0) - logits * x + torch.log1p(torch.exp(-logits.abs()))).sum(dim=(1, 2, 3))
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
    return (recon + beta * kl).mean(), recon.mean(), kl.mean()


def build():
    return CVAE()


def train(model, loader, budget_s, log=print, train_dir=None, max_epochs: int = 30, lr: float = 1e-3,
          beta: float = 1.0, **_):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    monitor = EpochMonitor(train_dir)          # grille + précision du juge par epoch (graines hors protocole)
    t0, ep, stopped = time.time(), 0, False
    stats = {}
    while ep < max_epochs and not stopped:
        model.train()
        sums = torch.zeros(3)
        n = 0
        for x, y in loader:
            logits, mu, logvar = model(x, y)
            loss, rec, kl = vae_loss(logits, x, mu, logvar, beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += torch.tensor([loss.item(), rec.item(), kl.item()]) * len(x)
            n += len(x)
            if time.time() - t0 > budget_s:
                stopped = True
                break
        ep += 1
        loss, rec, kl = (sums / n).tolist()
        row = monitor(ep, lambda lab, gens: generate(model, lab, gens),
                      loss=loss, recon=rec, kl=kl, time_s=time.time() - t0)
        stats = {"epochs": ep, **{k: v for k, v in row.items() if k not in ("epoch", "time_s")}}
        judge_txt = f"  juge={row['judge_acc']:.3f}" if "judge_acc" in row else ""
        log(f"epoch {ep}  -ELBO={loss:.2f}  recon={rec:.2f}  KL={kl:.2f}{judge_txt}  ({time.time() - t0:.0f}s)")
    if stopped:
        log(f"Budget de temps atteint ({budget_s:.0f}s) : arrêt en cours d'epoch {ep}.")
    return stats


@torch.no_grad()
def generate(model, labels, gens, **opts):
    model.eval()
    z = randn_per_sample(gens, (model.latent_dim,))
    return model.decode(z, labels)
