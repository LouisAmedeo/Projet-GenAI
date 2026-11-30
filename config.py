"""Configuration commune à tous les niveaux. Ne changer qu'une chose à la fois."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "outputs"
PROTOCOL_DIR = ROOT / "protocol"
REPORT_DIR = ROOT / "report"
RESULTS_CSV = ROOT / "results.csv"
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

DEVICE = "cpu"
