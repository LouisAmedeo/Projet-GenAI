"""Niveau 1 : GAN conditionnel (cDCGAN). Mêmes données, mêmes classes et même taille (28x28) que le niveau 0.

- Générateur : (z de dimension 64, embedding de classe) -> 128x7x7 -> 14x14 -> 28x28, tanh (sorties en [-1, 1]).
- Discriminateur à projection (Miyato & Koyama, 2018) : D(x, y) = psi(h) + <embed(y), h>, avec spectral norm
  et sans BatchNorm (la stabilité vient du spectral norm).
- Pertes écrites à la main : BCE non saturante (par défaut) ou hinge (`--hp loss=hinge`).
- À chaque epoch (src/monitor.py) : pertes D/G, D(x), D(G(z)), précision du juge, entropie et diversité,
  dans outputs/level1_<variante>/train/history.csv, plus une grille par epoch. C'est ce qui permet de
  voir l'instabilité et l'effondrement de mode.

En génération, G est en mode eval : la BatchNorm utilise ses statistiques globales, donc chaque image
ne dépend que de sa graine, pas des autres images du batch.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from config import NUM_CLASSES
from src.monitor import EpochMonitor
from src.utils import randn_per_sample

Z_DIM = 64


class Generator(nn.Module):
    def __init__(self, z_dim: int = Z_DIM, n_classes: int = NUM_CLASSES, emb_dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(n_classes, emb_dim)
        self.fc = nn.Sequential(nn.Linear(z_dim + emb_dim, 128 * 7 * 7, bias=False),
                                nn.BatchNorm1d(128 * 7 * 7), nn.ReLU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),   # 14x14
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh(),                                     # 28x28
        )

    def forward(self, z, y):
        h = self.fc(torch.cat([z, self.embed(y)], 1))
        return self.net(h.view(-1, 128, 7, 7))


class Discriminator(nn.Module):
    def __init__(self, n_classes: int = NUM_CLASSES, hid: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 64, 4, 2, 1)), nn.LeakyReLU(0.2),     # 14x14
            spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),   # 7x7
            nn.Flatten(),
            spectral_norm(nn.Linear(128 * 7 * 7, hid)), nn.LeakyReLU(0.2),
        )
        self.psi = spectral_norm(nn.Linear(hid, 1))
        self.embed = spectral_norm(nn.Embedding(n_classes, hid))

    def forward(self, x, y):           # x en [-1, 1], renvoie un logit par image
        h = self.net(x)
        return self.psi(h).squeeze(1) + (self.embed(y) * h).sum(1)


class CGAN(nn.Module):
    def __init__(self, z_dim: int = Z_DIM):
        super().__init__()
        self.z_dim = z_dim
        self.G = Generator(z_dim)
        self.D = Discriminator()


def d_loss(d_real, d_fake, kind):
    if kind == "hinge":
        return F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
    # BCE sur logits : -log sigmoid(r) - log(1 - sigmoid(f)) = softplus(-r) + softplus(f)
    return F.softplus(-d_real).mean() + F.softplus(d_fake).mean()


def g_loss(d_fake, kind):
    if kind == "hinge":
        return -d_fake.mean()
    return F.softplus(-d_fake).mean()      # non saturante : -log sigmoid(D(G(z)))


def build():
    return CGAN()


def train(model, loader, budget_s, log=print, train_dir=None, max_epochs: int = 100,
          lr: float = 2e-4, loss: str = "bce", **_):
    G, D = model.G, model.D
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    monitor = EpochMonitor(train_dir)
    t0, ep, stopped, row = time.time(), 0, False, {}

    while ep < max_epochs and not stopped:
        G.train()
        D.train()
        s = torch.zeros(4)
        n = 0
        for x, y in loader:
            real = x * 2 - 1
            z = torch.randn(len(x), model.z_dim, device=x.device)
            fake = G(z, y)

            # Discriminateur
            d_real, d_fake = D(real, y), D(fake.detach(), y)
            ld = d_loss(d_real, d_fake, loss)
            opt_d.zero_grad()
            ld.backward()
            opt_d.step()

            # Générateur
            lg = g_loss(D(fake, y), loss)
            opt_g.zero_grad()
            lg.backward()
            opt_g.step()

            s += torch.tensor([ld.item(), lg.item(),
                               torch.sigmoid(d_real).mean().item(), torch.sigmoid(d_fake).mean().item()]) * len(x)
            n += len(x)
            if time.time() - t0 > budget_s:
                stopped = True
                break
        ep += 1
        ld, lg, dx, dgz = (s / n).tolist()
        G.eval()
        row = monitor(ep, lambda lab, gens: generate(model, lab, gens),
                      loss_d=ld, loss_g=lg, d_real=dx, d_fake=dgz, time_s=time.time() - t0)
        judge_txt = (f"  juge={row['judge_acc']:.3f}  entropie={row['pred_entropy']:.3f}  div={row['diversity']:.1f}"
                     if "judge_acc" in row else "")
        log(f"epoch {ep}  L_D={ld:.3f}  L_G={lg:.3f}  D(x)={dx:.2f}  D(G(z))={dgz:.2f}{judge_txt}  ({time.time() - t0:.0f}s)")
    if stopped:
        log(f"Budget de temps atteint ({budget_s:.0f}s) : arrêt en cours d'epoch {ep}.")
    return {"epochs": ep, **{k: v for k, v in row.items() if k not in ("epoch", "time_s")}}


@torch.no_grad()
def generate(model, labels, gens, **opts):
    model.G.eval()
    z = randn_per_sample(gens, (model.z_dim,))
    return (model.G(z, labels) + 1) / 2
