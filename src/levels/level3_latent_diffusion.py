"""Niveau 3 (extension) : diffusion latente dans l'espace du VAE du niveau 0. À IMPLÉMENTER.

Piste :
- charger le CVAE entraîné au niveau 0 (checkpoints/level0_base.pt), le geler ;
- encoder tout le jeu d'entraînement -> latents mu (dimension 16), normalisés (moyenne/écart-type) ;
- entraîner un petit MLP de débruitage conditionnel (temps + classe, CFG) sur ces latents,
  en réutilisant le planning de bruit et l'échantillonneur DDIM du niveau 2 ;
- generate : z_T = randn_per_sample(gens, (16,)) -> DDIM -> dénormaliser -> vae.decode(z, labels).
- À comparer au niveau 2 : temps pour 100 images (attendu : >= 5x plus rapide) et précision du juge.
"""


def build():
    raise NotImplementedError("Niveau 3 (diffusion latente) pas encore implémenté")


def train(model, loader, budget_s, log=print, **hp):
    raise NotImplementedError


def generate(model, labels, gens, **opts):
    raise NotImplementedError
