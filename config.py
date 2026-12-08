"""Configuration commune à tous les niveaux. Ne changer qu'une chose à la fois."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
# Run évalué : par défaut le run principal (GPU). Pour un autre run (ex. runs/cpu_portable), définir GENAI_RUN :
#   GENAI_RUN=runs/cpu_portable python eval.py   -> lit <run>/outputs, écrit <run>/report et <run>/results.csv
_RUN = ROOT / os.environ["GENAI_RUN"] if os.environ.get("GENAI_RUN") else None
OUT_DIR = _RUN / "outputs" if _RUN else ROOT / "outputs"
PROTOCOL_DIR = ROOT / "protocol"
REPORT_DIR = _RUN / "report" if _RUN else ROOT / "report"
RESULTS_CSV = _RUN / "results.csv" if _RUN else ROOT / "results.csv"
SEEDS_FILE = PROTOCOL_DIR / "seeds.json"

# --- Données (identiques pour tous les niveaux) ---
DATASET = "FashionMNIST"  # licence MIT
IMG_SIZE = 28
CHANNELS = 1
CLASSES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
           "Sandale", "Chemise", "Basket", "Sac", "Bottine"]
NUM_CLASSES = len(CLASSES)

# --- Protocole ---
N_GEN_PER_CLASS = 100          # 100 x 10 classes = 1 000 images par niveau
N_GRID_SEEDS = 16              # grille « 16 <classe> » avec les mêmes graines à chaque niveau
GLOBAL_SEED = 2026             # sert uniquement à tirer la liste de graines du protocole
TRAIN_BUDGET_MIN = 30          # entraînement plafonné à 30 min sur portable

# Calcul : GPU CUDA s'il y en a un (ex. Colab T4), sinon CPU. Forcer avec DEVICE=cpu python train.py ...
# Le bruit de chaque image est toujours tiré sur CPU avec sa graine (src/utils.py) : mêmes images de départ partout.
def _device() -> str:
    if "DEVICE" in os.environ:
        return os.environ["DEVICE"]
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = _device()
