"""Démo pour la vidéo : « dessine 16 <classe> » aux 4 niveaux, en direct, avec les graines de la grille du protocole.

    python video/demo.py --classe Bottine --ckpt-dir ../resultats_cpu/checkpoints
    python video/demo.py --classe Chemise --ckpt-dir ../resultats_cpu/checkpoints --save

Mêmes graines à chaque niveau : seule la méthode change d'une ligne à l'autre. Le temps de génération de chaque
niveau est affiché. Rien n'est écrit dans outputs/ ni dans results.csv (--save enregistre seulement video/demo_<classe>.png).
Les checkpoints des niveaux ne sont pas versionnés : utiliser ceux du run portable ou du run Colab.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, DEVICE                 # noqa: E402
from src.data import load_tensors                   # noqa: E402
from src.levels import get_level                    # noqa: E402
from src.utils import load_protocol, make_generators  # noqa: E402

NAMES = {0: "Niveau 0 · VAE", 1: "Niveau 1 · GAN", 2: "Niveau 2 · DDPM + CFG", 3: "Niveau 3 · diffusion latente"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classe", default="Bottine", choices=CLASSES)
    ap.add_argument("--ckpt-dir", default="checkpoints", help="dossier contenant level0_base.pt ... level3_base.pt")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    c = CLASSES.index(args.classe)
    seeds = load_protocol()["grid_seeds"]
    labels = torch.full((len(seeds),), c, dtype=torch.long).to(DEVICE)
    x_real, y_real = load_tensors(train=False)
    rows = [("Vraies images", x_real[y_real == c][: len(seeds)], None)]
    for level in range(4):
        mod = get_level(level)
        model = mod.build()
        model.load_state_dict(torch.load(Path(args.ckpt_dir) / f"level{level}_base.pt", map_location="cpu",
                                         weights_only=True))
        model.to(DEVICE).eval()
        t0 = time.time()
        with torch.no_grad():
            x = mod.generate(model, labels, make_generators(seeds)).clamp(0, 1).cpu()
        dt = time.time() - t0
        rows.append((NAMES[level], x, dt))
        print(f"{NAMES[level]} : 16 {args.classe.lower()}s en {dt:.2f} s ({DEVICE})")

    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.25 * len(rows) + 0.6))
    for ax, (name, imgs, dt) in zip(axes, rows):
        ax.imshow(torch.cat(list(imgs[:, 0]), 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(name + (f"   ({dt:.2f} s)" if dt is not None else ""), fontsize=10, loc="left")
        ax.axis("off")
    fig.suptitle(f"« Dessine 16 {args.classe.lower()}s » : mêmes graines à chaque niveau", fontsize=12)
    fig.tight_layout()
    if args.save:
        out = Path(__file__).resolve().parent / f"demo_{args.classe.lower()}.png"
        fig.savefig(out, dpi=130)
        print(f"-> {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
