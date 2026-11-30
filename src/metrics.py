"""Métriques. La FID dans l'espace du juge est écrite à la main (composant « sans framework »)."""
import numpy as np
import torch
from scipy import linalg

from config import NUM_CLASSES


def frechet_distance(f_real: torch.Tensor, f_gen: torch.Tensor) -> float:
    """FID = ||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^(1/2)), sur des features (N, d).
    Ici les features sont celles du juge (128 dimensions) et non celles d'Inception : c'est une FID « de domaine »,
    plus pertinente pour des images 28x28 en niveaux de gris. Elle est comparable entre niveaux à N fixé."""
    a, b = f_real.double().numpy(), f_gen.double().numpy()
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():                    # stabilisation numérique
        eps = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def per_class_accuracy(pred, labels) -> list[float]:
    return [(pred[labels == c] == c).float().mean().item() for c in range(NUM_CLASSES)]


def coverage(pred, labels, threshold: float = 0.5) -> float:
    """Part des classes dont au moins `threshold` des images sont reconnues par le juge."""
    return float(np.mean([a >= threshold for a in per_class_accuracy(pred, labels)]))


def pred_entropy(pred) -> float:
    """Entropie normalisée de la distribution des classes prédites (1 = toutes les classes à parts égales)."""
    p = torch.bincount(pred, minlength=NUM_CLASSES).float()
    p = p / p.sum()
    nz = p[p > 0]
    return max(0.0, float(-(nz * nz.log()).sum() / np.log(NUM_CLASSES)))     # évite « -0.000 » (une seule classe)


def intra_class_diversity(feats, labels) -> float:
    """Distance moyenne entre paires d'images d'une même classe (espace du juge), moyennée sur les classes."""
    vals = []
    for c in range(NUM_CLASSES):
        f = feats[labels == c]
        if len(f) > 1:
            d = torch.cdist(f, f)
            vals.append(d.sum().item() / (len(f) * (len(f) - 1)))
    return float(np.mean(vals))


def kid_inception(x_real, x_gen, subset_size: int = 100) -> float:
    """KID avec Inception (torchmetrics + torch-fidelity). Optionnel : lent sur CPU, télécharge les poids."""
    from torchmetrics.image.kid import KernelInceptionDistance
    kid = KernelInceptionDistance(subset_size=subset_size, normalize=True)
    for x, real in ((x_real, True), (x_gen, False)):
        for i in range(0, len(x), 100):
            kid.update(x[i:i + 100].repeat(1, 3, 1, 1), real=real)
    mean, _ = kid.compute()
    return float(mean)
