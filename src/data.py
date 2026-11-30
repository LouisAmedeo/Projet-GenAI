"""Chargement des données. Les images sortent toujours en [0, 1], forme (N, 1, 28, 28).
Chaque niveau fait sa propre mise à l'échelle (ex. [-1, 1] pour le GAN et la diffusion).

Le jeu d'entraînement tient en mémoire (60 000 x 784 floats = 188 Mo) : il est chargé une fois sur DEVICE et
découpé en batchs par TensorLoader, beaucoup plus rapide qu'un DataLoader image par image (surtout sur GPU)."""
import torch
from torchvision import datasets

from config import DATA_DIR, DATASET, DEVICE, NUM_CLASSES


def get_dataset(train: bool = True):
    cls = getattr(datasets, DATASET)
    return cls(DATA_DIR, train=train, download=True)


class TensorLoader:
    """Itère sur (x, y) par batchs, ordre mélangé à chaque epoch par un générateur à graine fixe."""

    def __init__(self, x, y, batch_size: int, shuffle: bool, seed: int):
        self.x, self.y, self.bs, self.shuffle = x, y, batch_size, shuffle
        self.dataset = x                                   # len(loader.dataset) = nombre d'images
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (len(self.x) + self.bs - 1) // self.bs

    def __iter__(self):
        idx = torch.randperm(len(self.x), generator=self.g) if self.shuffle else torch.arange(len(self.x))
        idx = idx.to(self.x.device)
        for i in range(0, len(idx), self.bs):
            j = idx[i:i + self.bs]
            yield self.x[j], self.y[j]


def get_loader(train: bool = True, batch_size: int = 128, shuffle: bool = True,
               max_per_class: int | None = None, seed: int = 0) -> TensorLoader:
    """max_per_class permet de réduire les données si l'entraînement dépasse 30 min."""
    x, y = load_tensors(train, per_class=max_per_class, seed=seed)
    return TensorLoader(x.to(DEVICE), y.to(DEVICE), batch_size, shuffle, seed)


def balanced_indices(ds, per_class: int, seed: int = 0) -> list[int]:
    targets = torch.as_tensor(ds.targets)
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in range(NUM_CLASSES):
        cand = (targets == c).nonzero().flatten()
        idx += cand[torch.randperm(len(cand), generator=g)[:per_class]].tolist()
    return idx


def load_tensors(train: bool = False, per_class: int | None = None, seed: int = 0):
    """Renvoie (x, y) en mémoire, sur CPU. per_class=None -> tout le split."""
    ds = get_dataset(train)
    x = ds.data.unsqueeze(1).float() / 255.0
    y = torch.as_tensor(ds.targets).long()
    if per_class is not None:
        idx = torch.tensor(balanced_indices(ds, per_class, seed))
        x, y = x[idx], y[idx]
    return x, y
