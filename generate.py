"""Génère les 1 000 images du protocole (une graine fixée par image) et la grille de référence.

    python generate.py --level 0
    python generate.py --level 2 --ckpt base --variant ddim50 --opt sampler=ddim --opt steps=50
    DEVICE=cpu python generate.py --level 2 --bench 100    # chronomètre seulement (rien n'est écrasé)

Le temps pour 100 images est enregistré deux fois dans results.csv : `gen_time_per_100_s` (celui du tableau) et
`gen_time_per_100_s_<device>` (cpu / cuda), pour comparer portable et GPU.
"""
import argparse
import time

import torch
from torchvision.utils import save_image

from config import CKPT_DIR, DEVICE, NUM_CLASSES, OUT_DIR
from src import results
from src.levels import get_level
from src.utils import load_protocol, make_generators


def parse_opts(items):
    opts = {}
    for it in items or []:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        opts[k] = v
    return opts


def run_generation(mod, model, labels, seeds, bs, opts):
    out = []
    for i in range(0, len(labels), bs):
        out.append(mod.generate(model, labels[i:i + bs].to(DEVICE), make_generators(seeds[i:i + bs]), **opts)
                   .clamp(0, 1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--ckpt", default="base", help="variante d'entraînement (checkpoint) à charger")
    ap.add_argument("--variant", default=None, help="nom de la variante générée (défaut : --ckpt)")
    ap.add_argument("--opt", action="append", help="option d'échantillonnage key=value (répétable)")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--bench", type=int, default=0, help="chronométrer N images seulement, sans rien sauvegarder")
    args = ap.parse_args()
    variant = args.variant or args.ckpt
    opts = parse_opts(args.opt)

    proto = load_protocol()
    mod = get_level(args.level)
    model = mod.build()
    model.load_state_dict(torch.load(CKPT_DIR / f"level{args.level}_{args.ckpt}.pt", map_location="cpu"))
    model.to(DEVICE).eval()

    labels = torch.tensor([s["label"] for s in proto["samples"]])
    seeds = [s["seed"] for s in proto["samples"]]

    if DEVICE != "cpu":      # échauffement GPU (initialisation CUDA) hors chronomètre
        run_generation(mod, model, labels[:2], seeds[:2], 2, opts)
    run = results.new_run_id(f"gen-L{args.level}")
    if args.bench:
        t0 = time.time()
        n = len(run_generation(mod, model, labels[:args.bench], seeds[:args.bench], args.batch_size, opts))
        per100 = (time.time() - t0) / n * 100
        results.log(run, args.level, variant, f"gen_time_per_100_s_{DEVICE}", per100, notes=str(opts) if opts else "")
        print(f"{n} images sur {DEVICE} : {per100:.2f}s / 100 images (rien n'est sauvegardé)")
        return

    t0 = time.time()
    images = run_generation(mod, model, labels, seeds, args.batch_size, opts)
    per100 = (time.time() - t0) / len(images) * 100

    # Grille : une ligne par classe, mêmes graines de grille à chaque niveau.
    g_seeds = proto["grid_seeds"]
    g_labels = torch.arange(NUM_CLASSES).repeat_interleave(len(g_seeds))
    grid = run_generation(mod, model, g_labels, g_seeds * NUM_CLASSES, args.batch_size, opts)

    out = OUT_DIR / f"level{args.level}_{variant}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"images": (images * 255).round().to(torch.uint8), "labels": labels, "seeds": seeds,
                "grid": (grid * 255).round().to(torch.uint8), "grid_seeds": g_seeds,
                "level": args.level, "variant": variant, "ckpt": args.ckpt, "opts": opts}, out / "samples.pt")
    save_image(grid, out / "grid.png", nrow=len(g_seeds), padding=1, pad_value=1.0)

    results.log(run, args.level, variant, "gen_time_per_100_s", per100,
                notes=f"device={DEVICE}" + (f" {opts}" if opts else ""))
    results.log(run, args.level, variant, f"gen_time_per_100_s_{DEVICE}", per100, notes=str(opts) if opts else "")
    print(f"{len(images)} images -> {out}  ({per100:.2f}s / 100 images)")


if __name__ == "__main__":
    main()
