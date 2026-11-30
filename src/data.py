"""Chargement des données. Les images sortent toujours en [0, 1], forme (N, 1, 28, 28).
Chaque niveau fait sa propre mise à l'échelle (ex. [-1, 1] pour le GAN et la diffusion)."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import DATA_DIR, DATASET, NUM_CLASSES


def get_dataset(train: bool = True):
    cls = getattr(datasets, DATASET)
    return cls(DATA_DIR, train=train, download=True, transform=transforms.ToTensor())


def get_loader(train: bool = True, batch_size: int = 128, shuffle: bool = True,
               max_per_class: int | None = None, seed: int = 0) -> DataLoader:
    """max_per_class permet de réduire les données si l'entraînement dépasse 30 min."""
    ds = get_dataset(train)
    if max_per_class is not None:
        ds = Subset(ds, balanced_indices(ds, max_per_class, seed))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=0)


def balanced_indices(ds, per_class: int, seed: int = 0) -> list[int]:
    targets = torch.as_tensor(ds.targets)
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in range(NUM_CLASSES):
        cand = (targets == c).nonzero().flatten()
        idx += cand[torch.randperm(len(cand), generator=g)[:per_class]].tolist()
    return idx


def load_tensors(train: bool = False, per_class: int | None = None, seed: int = 0):
    """Renvoie (x, y) en mémoire. per_class=None -> tout le split."""
    ds = get_dataset(train)
    x = ds.data.unsqueeze(1).float() / 255.0
    y = torch.as_tensor(ds.targets).long()
    if per_class is not None:
        idx = torch.tensor(balanced_indices(ds, per_class, seed))
        x, y = x[idx], y[idx]
    return x, y
