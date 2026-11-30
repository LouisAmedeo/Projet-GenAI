# Atelier de vêtements génératif : du VAE à la diffusion latente

Antoine Ferrer · Louis Amedeo · IA Générative, Data&IA App · Dr Issam Falih · 20 décembre 2026

> Squelette (4 pages max). Chaque chiffre vient de `python eval.py` : copier les tableaux de `report/*.md`, ne rien saisir à la main.

## 1. Problème

Générer à la demande des vignettes de vêtements par catégorie (« 16 bottines », « 16 chemises »…) pour des maquettes
de catalogue ou pour enrichir un jeu d'entraînement. Fashion-MNIST (Zalando, licence MIT), 28×28, 10 classes.
Question : que rapporte chaque niveau (VAE → GAN → diffusion → diffusion latente), mesuré avec un protocole identique ?

## 2. Protocole (figé le 30/11/2026, avant le niveau 1)

- 1 000 images par niveau (100 par classe), une graine fixée par image (`protocol/seeds.json`).
- Juge : petit CNN entraîné une seule fois (précision sur les 10 000 vraies images de test : **…**).
- Métriques : précision du juge (IC 95 %), couverture, entropie des prédictions, diversité intra-classe, FID dans
  l'espace du juge (écrite à la main), test humain à l'aveugle (≥ 10 personnes), coût (entraînement ≤ 30 min CPU,
  temps pour 100 images).
- Un changement à la fois : 0 → 1 (VAE → GAN), 1 → 2 (GAN → diffusion), 2 → 3 (pixels → latents du VAE).
- Machine : … (CPU, secteur, mode économie coupé).

## 3. Résultats niveau 0 → 3

<!-- coller report/results_table.md (lignes base + réel) -->

Figure : `report/conditions.png` (Bottine, Chemise, Sac, mêmes graines à chaque niveau).

### Cas par cas

<!-- coller report/case_by_case.md -->

### DDPM vs DDIM selon le nombre de pas, effet de la guidance

Figure : `report/steps_curve.png` ; variantes `w0` / `w4` du tableau.

### Critères de la fiche

<!-- coller report/criteria.md -->

## 4. Analyse d'erreurs (≥ 5 par niveau)

<!-- résumer report/errors.md : types d'erreurs récurrents par niveau (flou → Chemise/T-shirt confondus ; GAN :
     effondrement de mode sur Sac ? ; diffusion : …) -->

## 5. Limites

- FID calculée dans l'espace du juge (128 dimensions), pas Inception : comparable entre niveaux, pas avec la littérature.
- Le juge est aussi le critère de réussite : un générateur peut « plaire au juge » sans être réaliste (d'où le test humain).
- Budget de 30 min CPU : le niveau 2 n'a vu que … pas d'entraînement ; un U-Net plus large ferait mieux avec plus de temps.
- …

## 6. Usage des assistants IA

<!-- reprendre le tableau de la section « Usage des assistants IA » du README -->
