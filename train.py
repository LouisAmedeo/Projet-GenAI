"""Entraîne un niveau dans le budget de temps (30 min par défaut) et enregistre le coût dans results.csv.

    python train.py --level 0
    python train.py --level 0 --variant beta05 --hp beta=0.5       # une variante = un seul changement
    python train.py --level 1 --variant hinge --hp loss=hinge
"""
import argparse
import time

import torch

from config import CKPT_DIR, DEVICE, OUT_DIR, TRAIN_BUDGET_MIN
from generate import parse_opts
from src import results
from src.data import get_loader
from src.levels import get_level
from src.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--budget-min", type=float, default=TRAIN_BUDGET_MIN)
    ap.add_argument("--max-per-class", type=int, default=None, help="réduire les données si trop lent")
    ap.add_argument("--batch-size", type=int, default=None, help="défaut : BATCH_SIZE du niveau, sinon 128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hp", action="append", help="hyperparamètre key=value passé à train() (répétable)")
    args = ap.parse_args()
    hp = parse_opts(args.hp)

    # Sur CPU ARM (Mac M1/M2), le backward des convolutions est ~1,5x plus rapide sans NNPACK (mesuré le 30/11/2026).
    # Cela ne change que la vitesse, pas les calculs (écarts de l'ordre de 1e-7). Sans effet sur GPU.
    torch.backends.nnpack.set_flags(False)
    set_seed(args.seed)
    mod = get_level(args.level)
    run = results.new_run_id(f"train-L{args.level}")
    model = mod.build().to(DEVICE)
    bs = args.batch_size or getattr(mod, "BATCH_SIZE", 128)
    loader = get_loader(train=True, batch_size=bs, max_per_class=args.max_per_class, seed=args.seed)
    print(f"Niveau {args.level} / {args.variant} sur {DEVICE} : {len(loader.dataset)} images, batch {bs}, "
          f"budget {args.budget_min} min, hp={hp}")

    train_dir = OUT_DIR / f"level{args.level}_{args.variant}" / "train"   # courbes et grilles par epoch
    train_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = mod.train(model, loader, budget_s=args.budget_min * 60, log=print, train_dir=train_dir, **hp)
    dt = time.time() - t0

    CKPT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CKPT_DIR / f"level{args.level}_{args.variant}.pt")
    notes = f"device={DEVICE} n_train={len(loader.dataset)} batch={bs}" + (f" hp={hp}" if hp else "")
    results.log(run, args.level, args.variant, "train_time_s", dt, seed=args.seed, notes=notes)
    for k, v in (stats or {}).items():
        results.log(run, args.level, args.variant, f"train_{k}", v, seed=args.seed, notes=notes)
    print(f"Terminé en {dt:.0f}s -> checkpoints/level{args.level}_{args.variant}.pt")


if __name__ == "__main__":
    main()
