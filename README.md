# Atelier de vêtements génératif : projet IA Générative (parcours Image)

Antoine Ferrer · Louis Amedeo · Data&IA App · Dr Issam Falih

Quatre niveaux génératifs conditionnés par classe sur **Fashion-MNIST** (28×28, 10 classes, licence MIT), tous mesurés
avec le **même protocole** : 1 000 images avec des graines figées et un classifieur juge entraîné une seule fois.

| Niveau | Modèle | Fichier | État |
|---|---|---|---|
| 0 | VAE conditionnel (référence) | `src/levels/level0_vae.py` | ✅ |
| 1 | GAN conditionnel (discriminateur à projection, spectral norm) | `src/levels/level1_gan.py` | ✅ |
| 2 | DDPM conditionnel + CFG (petit U-Net, EMA), DDPM vs DDIM | `src/levels/level2_ddpm.py` + `src/diffusion.py` | ✅ |
| 3 | Diffusion latente sur le VAE du niveau 0 (MLP de débruitage, même DDIM) | `src/levels/level3_latent_diffusion.py` | ✅ |

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # CPU suffit
```

Sur portable : brancher le secteur et couper le mode économie d'énergie avant d'entraîner (le budget de 30 min et le
coût mesuré en dépendent). Le code utilise le GPU CUDA s'il y en a un, sinon le CPU (`DEVICE=cpu` pour forcer).

## Données

`data/FashionMNIST/raw/*.gz` (~31 Mo) est inclus dans le dépôt : Fashion-MNIST, © Zalando SE, licence MIT
(https://github.com/zalandoresearch/fashion-mnist). torchvision lit ces archives directement : aucun
téléchargement n'est nécessaire.

## Tout relancer

En une commande (~2 h sur CPU, heure de fin affichée à chaque étape, journaux dans `logs/`) :

```bash
python run_all.py --list    # étapes et estimations
python run_all.py           # tout ; reprise possible avec --from N, ou --resume (saute ce qui est déjà fait)
```

### Sur GPU (Colab T4)

Ouvrir `colab.ipynb` dans Colab (GPU T4) et lancer les cellules : clone du dépôt privé (token `GH_TOKEN` dans les
Secrets Colab) ou import d'un zip, sorties sur Google Drive (reprise après déconnexion), `python run_all.py --resume`,
puis téléchargement de `resultats.zip` à décompresser dans le dépôt. Le bruit de chaque image est tiré sur CPU avec
sa graine : les mêmes graines donnent les mêmes points de départ sur GPU et sur portable.

Coût sur portable (« faisable sans GPU »), à partir des checkpoints entraînés sur GPU :

```bash
for L in 0 1 2 3; do DEVICE=cpu python generate.py --level $L --bench 100; done   # -> gen_time_per_100_s_cpu
```

### Run complet sur portable, sans GPU (`runs/cpu_portable/`)

Le même protocole a été entièrement exécuté sur le CPU d'un portable (Windows, 4 threads, 30 min par niveau) :
images, journaux (`logs/`) et `results.csv` sont dans `runs/cpu_portable/`, évalués avec le même juge
(`checkpoints/judge.pt`). Recalculer ses tableaux (-> `runs/cpu_portable/report/`) :

```bash
GENAI_RUN=runs/cpu_portable python eval.py
```

Étape par étape :

```bash
python make_protocol.py              # 1. fige les graines (une seule fois, avant le niveau 1)
python train_judge.py                # 2. classifieur juge (une seule fois)
python train.py --level 0            # 3. entraînement (<= 30 min), coût -> results.csv
python generate.py --level 0         # 4. 1 000 images + grille -> outputs/level0_base/
python train.py --level 3            #    (après le niveau 0 : réutilise checkpoints/level0_base.pt)
python eval.py                       # 5. recalcule tous les chiffres -> report/ + results.csv
```

Variantes (**un seul changement à la fois**) :

```bash
python train.py --level 0 --variant beta05 --hp beta=0.5
python train.py --level 1 --variant hinge  --hp loss=hinge
```

Niveau 2 : la variante `base` = DDIM 50 pas, guidance w=2. Les autres variantes réutilisent le même checkpoint
et ne changent qu'un seul paramètre d'échantillonnage :

```bash
python generate.py --level 2                                                        # base : DDIM 50, w=2
python generate.py --level 2 --variant ddpm1000 --opt sampler=ddpm --opt steps=1000 # DDPM d'origine (lent)
python generate.py --level 2 --variant ddpm50   --opt sampler=ddpm --opt steps=50
python generate.py --level 2 --variant ddim10   --opt steps=10
python generate.py --level 2 --variant ddim100  --opt steps=100
python generate.py --level 2 --variant w0       --opt w=0                           # sans guidance
python generate.py --level 2 --variant w4       --opt w=4
```

Suivi de l'entraînement (instabilité, effondrement de mode) : `outputs/level<N>_<variante>/train/`
contient une grille par epoch et `history.csv` (pertes, D(x), D(G(z)), précision du juge, entropie, diversité),
calculés avec des graines hors protocole.

Test humain à l'aveugle (≥ 10 personnes), les 4 niveaux dans un seul test de 48 images (6 par niveau + 24 réelles) :

```bash
python human_test.py make-mix                 # -> outputs/human_test/mix/quiz.html + planche.png (+ key.csv, à ne pas montrer)
python human_test.py score-mix codes.txt      # une ligne par participant : le code affiché en fin de quiz
python human_test.py make-mix-inverse         # -> quiz_inverse.html : mêmes images, couleurs inversées (test principal)
python human_test.py report-mix               # les deux versions -> report/human_test.md + results.csv
```

`quiz.html` s'ouvre dans un navigateur : une image à la fois, « Réelle » / « Générée ». Plusieurs personnes peuvent
passer à la suite sur le même ordinateur (« Toutes les réponses » donne les codes à copier dans `codes.txt`).
**Depuis le 08/12/2026, le test principal est `quiz_inverse.html`** (codes dans `codes_inverse.txt`) : en couleurs
d'origine, le test ne distinguait aucun niveau (voir `protocol/PROTOCOLE.md`).
Taux de détection d'un niveau = ½ (part de ses images repérées comme générées + part des vraies images reconnues) :
50 % = indiscernable.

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
| Erreurs | `outputs/<niveau>/errors.png` + `errors.csv` : remplir la colonne `commentaire` (≥ 5 par niveau) ; les commentaires sont conservés quand on relance `eval.py` et regroupés dans `report/errors.md` |

La ligne **« réel »** du tableau (1 000 vraies images d'entraînement) donne la borne atteignable pour chaque métrique.

Sorties de `eval.py` dans `report/` : `results_table.md` (avec IC à 95 % sur la précision), `case_by_case.md`
(N → N+1, chaque variante → sa base, et 0 → 3 qui partagent le décodeur), `criteria.md` (critères chiffrés de la fiche),
`errors.md`, `steps_curve.png` (DDPM vs DDIM selon le nombre de pas), `conditions.png` (Bottine, Chemise, Sac aux
quatre niveaux, mêmes graines), `training_curves.png` (suivi d'entraînement, équilibre D/G du GAN).

## Composants écrits sans framework

- perte du VAE (BCE stable + KL), dans `src/levels/level0_vae.py` ;
- pertes du GAN (BCE non saturante, hinge), dans `src/levels/level1_gan.py` ;
- FID, dans `src/metrics.py` ;
- planning de bruit (linéaire, cosinus) et échantillonneur DDIM généralisé (eta=0 : DDIM, eta=1 : DDPM), dans `src/diffusion.py`.

## Rapport et vidéo

```bash
python report/make_pdf.py --figure conditions.png --figure steps_curve.png   # report/RAPPORT.md -> RAPPORT.pdf (4 pages)
python video/demo.py --classe Bottine --ckpt-dir ../resultats_cpu/checkpoints  # démo en direct : 16 bottines aux 4 niveaux
python video/make_slides.py                                                   # video/slides.pdf (test humain relu dans results.csv)
```

Les checkpoints des niveaux ne sont pas versionnés : `demo.py` prend ceux du run portable ou du run Colab (`--ckpt-dir`).

## Reproductibilité

- `protocol/seeds.json` : une graine par image, figée (voir `protocol/PROTOCOLE.md`).
- `results.csv` : une ligne par mesure (date, run, niveau, variante, graine, device), jamais écrasée.
- Versionnés pour que `eval.py` recalcule tout sans ré-entraîner : `checkpoints/judge.pt` (le juge, entraîné une
  seule fois) et `outputs/*/samples.pt` (les 1 000 images de chaque niveau, ~1 Mo).

## Usage des assistants IA

Détail dans la section 6 du rapport. Les décisions (thème, protocole, critères, niveaux, variantes, interprétation)
sont celles de l'équipe.

| Période | Outil | Usage | Fichiers |
|---|---|---|---|
| 30/11 – 20/12/2026 | Claude (Claude Code) | aide au débogage des modèles, écrits à partir des TP et du cours | `src/levels/`, `src/diffusion.py` |
| 30/11 – 20/12/2026 | Claude (Claude Code) | code d'exécution et d'évaluation, à partir de nos spécifications | `eval.py`, `run_all.py`, `human_test.py`, `colab.ipynb`, `report/make_pdf.py`, `video/` |
| 30/11 – 20/12/2026 | Claude (Claude Code) | aide à la rédaction du rapport | `report/RAPPORT.md` |
