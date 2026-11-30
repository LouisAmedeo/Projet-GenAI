"""Entraîne le classifieur juge une seule fois (à faire avant toute évaluation, puis ne plus y toucher)."""
import argparse
import time

import torch
import torch.nn.functional as F

from config import CKPT_DIR, DEVICE
from src import results
from src.data import get_loader, load_tensors
from src.judge import JUDGE_PATH, Judge, judge_batched
from src.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="ré-entraîner un juge existant (à justifier !)")
    args = ap.parse_args()
    if JUDGE_PATH.exists() and not args.force:
        raise SystemExit("Le juge existe déjà : il ne doit être entraîné qu'une fois.")

    set_seed(args.seed)
    run = results.new_run_id("judge")
    model = Judge().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = get_loader(train=True, batch_size=128, seed=args.seed)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in loader:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        print(f"epoch {ep + 1}/{args.epochs}  loss={tot / len(loader.dataset):.4f}  ({time.time() - t0:.0f}s)")

    model.eval()
    x_test, y_test = load_tensors(train=False)
    logits, _ = judge_batched(model, x_test)
    acc = (logits.argmax(1) == y_test).float().mean().item()
    print(f"Précision du juge sur les 10 000 vraies images de test : {acc:.4f}")

    CKPT_DIR.mkdir(exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, JUDGE_PATH)
    results.log(run, "judge", "base", "test_accuracy", acc, seed=args.seed, notes=f"device={DEVICE}")
    results.log(run, "judge", "base", "train_time_s", time.time() - t0, seed=args.seed, notes=f"device={DEVICE}")


if __name__ == "__main__":
    main()
