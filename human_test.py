"""Test humain à l'aveugle (>= 10 personnes) : « réelle ou générée ? ».

    python human_test.py make --tag level2_base --n 20     # planche numérotée + feuille de réponses vierge
    python human_test.py score --tag level2_base reponses/*.csv

Chaque participant remplit une copie de sheet.csv (colonne `reponse` : R = réelle, G = générée).
La clé (key.csv) n'est pas montrée aux participants.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import OUT_DIR
from src import results
from src.data import load_tensors


def make(tag, n, seed):
    d = torch.load(OUT_DIR / tag / "samples.pt")
    g = torch.Generator().manual_seed(seed)
    x_gen = d["images"].float() / 255
    gen_idx = torch.randperm(len(x_gen), generator=g)[: n // 2]
    x_real, _ = load_tensors(train=False)
    real_idx = torch.randperm(len(x_real), generator=g)[: n - n // 2]
    items = [(x_gen[i], "G") for i in gen_idx] + [(x_real[i], "R") for i in real_idx]
    order = torch.randperm(len(items), generator=g).tolist()
    items = [items[i] for i in order]

    folder = OUT_DIR / "human_test" / tag
    folder.mkdir(parents=True, exist_ok=True)
    cols = 5
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(items):
            ax.imshow(items[k][0][0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{k + 1}", fontsize=10)
    fig.suptitle("Réelle (R) ou générée (G) ?")
    fig.tight_layout()
    fig.savefig(folder / "planche.png", dpi=150)
    plt.close(fig)
    with open(folder / "key.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["id", "source"]] + [[k + 1, s] for k, (_, s) in enumerate(items)])
    with open(folder / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["id", "reponse"]] + [[k + 1, ""] for k in range(len(items))])
    print(f"-> {folder / 'planche.png'} ; feuille vierge : sheet.csv ; clé : key.csv")


def score(tag, files):
    folder = OUT_DIR / "human_test" / tag
    with open(folder / "key.csv", encoding="utf-8") as f:
        key = {r["id"]: r["source"] for r in csv.DictReader(f)}
    accs = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            ans = {r["id"]: r["reponse"].strip().upper() for r in csv.DictReader(f)}
        accs.append(sum(ans.get(i) == s for i, s in key.items()) / len(key))
        print(f"{fn} : {accs[-1]:.2%} de bonnes détections")
    mean = sum(accs) / len(accs)
    print(f"{len(accs)} participants, taux de détection moyen {mean:.2%} (50 % = indiscernable)")
    level, variant = tag.removeprefix("level").split("_", 1)
    run = results.new_run_id("human")
    results.log(run, level, variant, "human_detection_rate", mean, notes=f"n_participants={len(accs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "score"])
    ap.add_argument("--tag", required=True, help="ex. level2_base")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    make(args.tag, args.n, args.seed) if args.action == "make" else score(args.tag, args.files)


if __name__ == "__main__":
    main()
