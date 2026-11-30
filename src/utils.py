import json
import random

import numpy as np
import torch

from config import DEVICE, SEEDS_FILE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_protocol() -> dict:
    if not SEEDS_FILE.exists():
        raise SystemExit("protocol/seeds.json absent : lancez d'abord `python make_protocol.py`.")
    return json.loads(SEEDS_FILE.read_text(encoding="utf-8"))


def make_generators(seeds) -> list[torch.Generator]:
    """Un générateur par image : l'image i dépend uniquement de sa graine, pas de la taille de batch."""
    return [torch.Generator().manual_seed(int(s)) for s in seeds]


def randn_per_sample(gens: list[torch.Generator], shape: tuple) -> torch.Tensor:
    """Tire un bruit N(0, I) de forme `shape` pour chaque image, avec son propre générateur.
    Les niveaux de diffusion l'appellent aussi à chaque étape d'échantillonnage stochastique.
    Tirage sur CPU (identique sur toute machine), puis envoi sur DEVICE."""
    return torch.stack([torch.randn(shape, generator=g) for g in gens]).to(DEVICE)
