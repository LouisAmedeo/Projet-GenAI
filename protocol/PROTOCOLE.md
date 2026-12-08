# Protocole d'évaluation (figé avant le niveau 1)

Ce protocole est **commun aux quatre niveaux**. Il ne change plus une fois `seeds.json` créé.
Tout ajout est noté dans le journal en bas, **daté et justifié**.

## Données
- Fashion-MNIST, 10 classes, 28×28 niveaux de gris, licence MIT.
- Entraînement : les 60 000 images d'entraînement (ou un sous-ensemble équilibré `--max-per-class` si le budget de 30 min
  est dépassé ; dans ce cas, le même sous-ensemble pour tous les niveaux).
- Référence pour la FID : les 10 000 images de test.

## Génération
- 1 000 images par niveau et par variante : 100 par classe, **une graine fixée par image** (`seeds.json`, champ `samples`).
- Grille : 10 classes × 16 graines (`grid_seeds`), identique à chaque niveau.

## Juge
- Petit CNN (`src/judge.py`), entraîné **une seule fois** (`train_judge.py`), puis jamais modifié.

## Métriques
Précision du juge (globale et par classe), couverture, entropie des prédictions, diversité intra-classe, FID calculée dans
l'espace du juge, KID Inception (optionnelle), test humain à l'aveugle (≥ 10 personnes, 48 images mélangées dont
24 réelles, couleurs inversées : voir journal), temps d'entraînement, temps pour 100 images.

## Règles
- Un seul changement entre deux niveaux, ou entre deux variantes d'un niveau.
- Comparaison image par image : améliorées / dégradées entre niveaux successifs (`report/case_by_case.md`).
- Au moins 5 erreurs commentées par niveau (`outputs/<niveau>/errors.csv`).
- Entraînement ≤ 30 min par niveau (GPU T4 Colab, voir journal) ; temps de génération aussi mesurés sur CPU.

## Journal des modifications
| Date | Modification | Justification |
|---|---|---|
| 30/11/2026 | `seeds.json` créé (`make_protocol.py`, graine globale 2026), avant tout entraînement | gel du protocole |
| 30/11/2026 | Entraînements sur GPU T4 (Colab) au lieu du CPU du portable ; budget de 30 min inchangé, mêmes graines, même juge | CPU trop lent pour le niveau 2 (~3 epochs en 30 min mesurés sur Mac M2) ; le bruit reste tiré sur CPU avec la graine de chaque image, donc les points de départ sont identiques |
| 30/11/2026 | Test humain : un seul test mélangé de 48 images (6 par niveau + 24 réelles) au lieu de 20 images par niveau | 10 participants × 4 tests de 20 images serait trop long ; le taux par niveau est la précision équilibrée sur ses images et les vraies |
| 01/12/2026 | Run complet supplémentaire sur portable, CPU seul (Windows, 4 threads), même code et mêmes graines, 30 min par niveau : `runs/cpu_portable/` | vérifier que le protocole est « faisable sans GPU » dans le budget du sujet, et mesurer l'effet du budget de calcul (CPU 30 min contre GPU). Le portable s'est mis en veille pendant le niveau 3 et deux générations : ils ont été refaits le 01/12 ; les mesures faussées restent dans `logs/` et `results.csv`, `eval.py` utilise les dernières |
| 08/12/2026 | Juge unique : `checkpoints/judge.pt` (91,6 %). Le run CPU, d'abord jugé par un second juge entraîné sur le portable, est réévalué avec ce juge | le protocole impose un juge entraîné une seule fois ; vérifié avant : les deux juges donnent le même classement des niveaux et des runs |
| 08/12/2026 | Test humain principal en **couleurs inversées** (`quiz_inverse.html` : mêmes 48 images, même ordre, même clé, affichage pixel → 255 − pixel) ; la version d'origine devient un essai préliminaire | en couleurs d'origine, les 4 premiers participants étaient à ~50 % pour tous les niveaux, VAE flou compris : test non discriminant. L'inversion s'applique de la même façon aux vraies et aux générées. Décision prise après 4 participants (version d'origine) et 2 (version inversée) : nouveaux participants uniquement pour la version inversée |
