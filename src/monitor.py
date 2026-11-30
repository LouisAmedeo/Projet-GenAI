"""Suivi pendant l'entraînement : grille et mini-évaluation par le juge à chaque epoch.
Sert à repérer l'instabilité et l'effondrement de mode (précision qui oscille, entropie ou diversité qui chutent).
Les graines utilisées ici sont distinctes de celles du protocole : rien n'est réglé sur le jeu d'évaluation."""
import csv

import torch
from torchvision.utils import save_image

from config import DEVICE, NUM_CLASSES
from src import metrics
from src.judge import JUDGE_PATH, judge_batched, load_judge
from src.utils import make_generators

MONITOR_SEED_OFFSET = 10_000_000   # graines 10 000 000+ : hors protocole


class EpochMonitor:
    def __init__(self, train_dir, per_class: int = 50, grid_cols: int = 8):
        self.dir = train_dir
        self.labels = torch.arange(NUM_CLASSES).repeat_interleave(per_class)
        self.seeds = [MONITOR_SEED_OFFSET + i for i in range(len(self.labels))]
        self.grid_idx = torch.cat([torch.arange(c * per_class, c * per_class + grid_cols) for c in range(NUM_CLASSES)])
        self.grid_cols = grid_cols
        self.judge = load_judge() if JUDGE_PATH.exists() else None
        self.rows = []

    @torch.no_grad()
    def __call__(self, epoch: int, generate_fn, **train_stats) -> dict:
        x = generate_fn(self.labels.to(DEVICE), make_generators(self.seeds)).clamp(0, 1).cpu()
        if self.dir is not None:
            save_image(x[self.grid_idx], self.dir / f"epoch_{epoch:03d}.png", nrow=self.grid_cols, padding=1, pad_value=1.0)
        row = {"epoch": epoch, **train_stats}
        if self.judge is not None:
            logits, feats = judge_batched(self.judge, x)
            pred = logits.argmax(1)
            row.update(judge_acc=(pred == self.labels).float().mean().item(),
                       pred_entropy=metrics.pred_entropy(pred),
                       diversity=metrics.intra_class_diversity(feats, self.labels))
        self.rows.append(row)
        if self.dir is not None:
            with open(self.dir / "history.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.rows[-1]))
                w.writeheader()
                w.writerows(self.rows)
        return row
