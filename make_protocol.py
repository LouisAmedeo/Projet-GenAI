"""Fige le protocole : liste des 1 000 (classe, graine) + graines de la grille.
À lancer UNE fois, avant le niveau 1. Le fichier n'est ensuite plus modifié
(tout ajout doit être daté et justifié dans protocol/PROTOCOLE.md)."""
import argparse
import json
from datetime import date

import numpy as np

from config import (CLASSES, DATASET, GLOBAL_SEED, IMG_SIZE, N_GEN_PER_CLASS, N_GRID_SEEDS,
                    NUM_CLASSES, PROTOCOL_DIR, SEEDS_FILE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="écrase un protocole existant (à justifier !)")
    args = ap.parse_args()
    if SEEDS_FILE.exists() and not args.force:
        raise SystemExit(f"{SEEDS_FILE} existe déjà : le protocole est figé.")

    rng = np.random.default_rng(GLOBAL_SEED)
    seeds = rng.choice(2**31 - 1, size=NUM_CLASSES * N_GEN_PER_CLASS + N_GRID_SEEDS, replace=False)
    samples = [{"idx": i, "label": i // N_GEN_PER_CLASS, "seed": int(s)}
               for i, s in enumerate(seeds[: NUM_CLASSES * N_GEN_PER_CLASS])]
    protocol = {
        "created": date.today().isoformat(),
        "dataset": DATASET, "img_size": IMG_SIZE, "classes": CLASSES,
        "n_per_class": N_GEN_PER_CLASS, "global_seed": GLOBAL_SEED,
        "grid_seeds": [int(s) for s in seeds[-N_GRID_SEEDS:]],
        "samples": samples,
    }
    PROTOCOL_DIR.mkdir(exist_ok=True)
    SEEDS_FILE.write_text(json.dumps(protocol, indent=1), encoding="utf-8")
    print(f"Protocole figé le {protocol['created']} : {len(samples)} images, "
          f"{N_GRID_SEEDS} graines de grille -> {SEEDS_FILE}")


if __name__ == "__main__":
    main()
