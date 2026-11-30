"""Registre des niveaux. Chaque module expose la même interface :

    build() -> nn.Module
    train(model, loader, budget_s, log) -> dict          # boucle d'entraînement, s'arrête à budget_s
    generate(model, labels, gens, **opts) -> Tensor      # images en [0, 1], forme (N, 1, 28, 28)

`gens` contient un torch.Generator par image (une graine par image, voir protocol/seeds.json).
"""
import importlib

LEVELS = {
    0: "src.levels.level0_vae",
    1: "src.levels.level1_gan",
    2: "src.levels.level2_ddpm",
    3: "src.levels.level3_latent_diffusion",
}


def get_level(level: int):
    return importlib.import_module(LEVELS[level])
