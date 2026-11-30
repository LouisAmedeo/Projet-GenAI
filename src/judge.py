"""Classifieur juge : entraîné UNE seule fois sur les vraies images, puis utilisé pour juger tous les niveaux.
Ses features (avant-dernière couche, 128 dimensions) servent aussi à la FID et à la diversité."""
import torch
import torch.nn as nn

from config import CKPT_DIR, DEVICE, NUM_CLASSES

JUDGE_PATH = CKPT_DIR / "judge.pt"


class Judge(nn.Module):
    def __init__(self, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 7x7
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def features(self, x):          # x en [0, 1]
        return self.body((x - 0.5) / 0.5)

    def forward(self, x):
        return self.head(self.features(x))


def load_judge() -> Judge:
    if not JUDGE_PATH.exists():
        raise SystemExit("Juge absent : lancez d'abord `python train_judge.py`.")
    j = Judge()
    j.load_state_dict(torch.load(JUDGE_PATH, map_location="cpu"))
    return j.to(DEVICE).eval()


@torch.no_grad()
def judge_batched(judge: Judge, x: torch.Tensor, bs: int = 500):
    """Renvoie (logits, features) pour toutes les images, sur CPU (x peut être sur CPU ou sur GPU)."""
    dev = next(judge.parameters()).device
    logits, feats = [], []
    for i in range(0, len(x), bs):
        f = judge.features(x[i:i + bs].to(dev))
        feats.append(f.cpu())
        logits.append(judge.head(f).cpu())
    return torch.cat(logits), torch.cat(feats)
