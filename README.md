# Atelier de vêtements génératif : projet IA Générative (parcours Image)

Antoine Ferrer · Louis Amedeo · Data&IA App · Dr Issam Falih

Quatre niveaux génératifs conditionnés par classe sur **Fashion-MNIST** (28×28, 10 classes, licence MIT), tous mesurés
avec le **même protocole** : 1 000 images avec des graines figées et un classifieur juge entraîné une seule fois.

| Niveau | Modèle | Fichier | État |
|---|---|---|---|
| 0 | VAE conditionnel (référence) | `src/levels/level0_vae.py` | ✅ |
| 1 | GAN conditionnel (discriminateur à projection, spectral norm) | `src/levels/level1_gan.py` | ✅ |
| 2 | DDPM conditionnel + CFG, DDPM vs DDIM | `src/levels/level2_ddpm.py` | en cours (réglage vitesse CPU) |
| 3 | Diffusion latente sur le VAE du niveau 0 | `src/levels/level3_latent_diffusion.py` | à faire |

## Installation

```bash
pip install -r requirements.txt      # CPU suffit
```

## Données

`data/FashionMNIST/raw/*.gz` (~31 Mo) est inclus dans le dépôt : Fashion-MNIST, © Zalando SE, licence MIT
(https://github.com/zalandoresearch/fashion-mnist). torchvision lit ces archives directement : aucun
téléchargement n'est nécessaire.

## Tout relancer

```bash
python make_protocol.py              # 1. fige les graines (une seule fois, avant le niveau 1)
python train_judge.py                # 2. classifieur juge (une seule fois)
python train.py --level 0            # 3. entraînement (<= 30 min), coût -> results.csv
python generate.py --level 0         # 4. 1 000 images + grille -> outputs/level0_base/
python eval.py                       # 5. recalcule tous les chiffres -> report/*.md + results.csv
```

Variantes (**un seul changement à la fois**) :

```bash
python train.py --level 0 --variant beta05 --hp beta=0.5
python train.py --level 1 --variant hinge  --hp loss=hinge
python generate.py --level 2 --ckpt base --variant ddim50 --opt sampler=ddim --opt steps=50
```

Suivi de l'entraînement (instabilité, effondrement de mode) : `outputs/level<N>_<variante>/train/`
contient une grille par epoch et `history.csv` (pertes, D(x), D(G(z)), précision du juge, entropie, diversité),
calculés avec des graines hors protocole.

Test humain à l'aveugle (≥ 10 personnes) :

```bash
python human_test.py make  --tag level2_base --n 20
python human_test.py score --tag level2_base reponses/*.csv
```

## Métriques (`eval.py`)

| Métrique | Ce qu'elle dit |
|---|---|
| Précision du juge | l'image ressemble-t-elle à la classe demandée ? (+ détail par classe) |
| Couverture | part des classes reconnues dans au moins 50 % des cas |
| Entropie des prédictions | 1 = toutes les classes produites à parts égales |
| Diversité | distance moyenne intra-classe dans l'espace du juge (à comparer à la ligne « réel ») |
| FID juge | distance de Fréchet entre images réelles et générées, calculée sur les features du juge (écrite à la main) |
| KID Inception | `--kid`, torchmetrics (optionnel, lent sur CPU) |
| Coût | temps d'entraînement, temps pour 100 images |
| Cas par cas | nombre d'images (même graine) améliorées ou dégradées d'un niveau à l'autre |
| Erreurs | `outputs/<niveau>/errors.png` + `errors.csv` (colonne commentaire, au moins 5 par niveau) |

La ligne **« réel »** du tableau (1 000 vraies images d'entraînement) donne la borne atteignable pour chaque métrique.

## Composants écrits sans framework

- perte du VAE (BCE stable + KL), dans `src/levels/level0_vae.py` ;
- pertes du GAN (BCE non saturante, hinge), dans `src/levels/level1_gan.py` ;
- FID, dans `src/metrics.py` ;
- (à venir) planning de bruit et échantillonneur DDIM, dans `src/levels/level2_ddpm.py`.

## Reproductibilité

- `protocol/seeds.json` : une graine par image, figée (voir `protocol/PROTOCOLE.md`).
- `results.csv` : une ligne par mesure (date, run, niveau, variante, graine), jamais écrasée.

## Usage des assistants IA

À compléter : outil, pour quoi, à quel endroit (ex. structure du dépôt générée avec Claude Code le 30/11/2026).
