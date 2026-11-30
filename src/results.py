"""results.csv : une ligne par mesure, avec date, niveau, variante, graine. Rien n'est jamais écrasé."""
import csv
from datetime import datetime

from config import RESULTS_CSV

FIELDS = ["date", "run", "level", "variant", "seed", "metric", "value", "notes"]


def new_run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def log(run: str, level, variant: str, metric: str, value, seed="", notes: str = "") -> None:
    new = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"date": datetime.now().isoformat(timespec="seconds"), "run": run,
                    "level": level, "variant": variant, "seed": seed, "metric": metric,
                    "value": f"{value:.6g}" if isinstance(value, float) else value, "notes": notes})


def read() -> list[dict]:
    if not RESULTS_CSV.exists():
        return []
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def latest(level, variant: str, metric: str):
    """Dernière valeur enregistrée pour (niveau, variante, métrique), ou None."""
    rows = [r for r in read() if r["level"] == str(level) and r["variant"] == variant
            and r["metric"] == metric]
    return float(rows[-1]["value"]) if rows else None
