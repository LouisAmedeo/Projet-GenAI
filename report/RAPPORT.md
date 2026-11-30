# Atelier de vêtements génératif : du VAE à la diffusion latente

Antoine Ferrer · Louis Amedeo · IA Générative, Data&IA App · Dr Issam Falih · décembre 2026

> Tous les chiffres de ce rapport sont recalculés par `python eval.py` à partir des images générées
> (`outputs/*/samples.pt`) et se retrouvent dans `report/results_table.md`, `case_by_case.md`, `criteria.md` et
> `results.csv`.

## 1. Problème

Une équipe e-commerce ou de stylisme veut des **vignettes de vêtements à la demande, par catégorie** (« 16 bottines »,
« 16 chemises »…), pour des maquettes de catalogue ou pour enrichir un jeu d'entraînement. Données : **Fashion-MNIST**
(Zalando Research, licence MIT), 60 000 images d'entraînement, 28×28 en niveaux de gris, 10 classes équilibrées,
sans donnée personnelle.

Question : que rapporte chaque niveau (0 VAE → 1 GAN → 2 diffusion avec guidance → 3 diffusion latente), mesuré
avec un protocole identique, et à quel coût ?

## 2. Protocole (figé le 30/11/2026, avant le niveau 1)

- **Mêmes données, même taille, mêmes classes** pour les quatre niveaux, tous conditionnés par la classe.
- **1 000 images par niveau** (100 par classe), **une graine fixée par image** (`protocol/seeds.json`). Le bruit
  initial de l'image *i* ne dépend que de sa graine, ce qui permet la **comparaison image par image** entre niveaux.
- **Juge** : petit CNN entraîné **une seule fois** sur les vraies images, puis gelé (91,6 % sur les 10 000 images de
  test). Ses features (128 dimensions) servent aussi à la FID et à la diversité.
- **Métriques** : précision du juge (IC à 95 %), couverture (classes reconnues ≥ 50 %), entropie des prédictions,
  diversité intra-classe, **FID dans l'espace du juge** (écrite à la main : comparable entre niveaux, pas avec la
  littérature, qui utilise Inception), luminosité, test humain à l'aveugle, coût.
- **Un seul changement par niveau** : 0 → 1 change la famille de modèle, 1 → 2 aussi, 2 → 3 ne change que l'espace
  (784 pixels → 16 dimensions latentes du VAE de niveau 0 ; même planning de bruit, même DDIM, même guidance).
- **Matériel** : entraînements sur GPU T4 (Google Colab gratuit), chacun plafonné à 30 min. Génération mesurée aussi
  sur CPU (Mac M2) pour vérifier que le système est utilisable sans GPU.
- **Composants écrits sans framework** : perte du VAE (BCE stable + KL), pertes du GAN, planning de bruit, bruitage
  q(x_t | x_0), échantillonneur DDIM généralisé (η = 0 : DDIM, η = 1 : DDPM), guidance sans classifieur, FID.

## 3. Résultats niveau 0 → 3

| Niveau | Précision du juge | Couverture | FID juge ↓ | Diversité | Entraînement | 100 images : GPU / CPU |
|---|---|---|---|---|---|---|
| Vraies images (borne) | 93,5 % ± 1,5 | 10/10 | 5,4 | 24,8 | – | – |
| **0 · VAE conditionnel** | 81,7 % ± 2,4 | 9/10 | 81,8 | 20,5 | 70 s | 0,005 s / 0,01 s |
| **1 · GAN conditionnel** | 92,2 % ± 1,7 | 10/10 | **14,2** | 23,1 | 948 s | 0,006 s / 0,01 s |
| **2 · DDPM + CFG (w = 2, DDIM 50 pas)** | **98,7 % ± 0,7** | 10/10 | 70,0 | 20,9 | 1 538 s | 0,59 s / 6,74 s |
| **3 · diffusion latente (w = 2, DDIM 50)** | 92,8 % ± 1,6 | 10/10 | 42,9 | 20,4 | 427 s + VAE | 0,08 s / 0,07 s |

Figure `report/conditions.png` : les trois conditions de la fiche (Bottine, Chemise, Sac), mêmes graines à chaque
niveau. Figure `report/training_curves.png` : précision du juge pendant l'entraînement.

**Cas par cas** (mêmes graines, réussite = le juge reconnaît la classe demandée) :

| De → vers | Améliorées | Dégradées | Solde |
|---|---|---|---|
| 0 → 1 | 154 | 49 | +105 |
| 1 → 2 | 73 | 8 | +65 |
| 2 → 3 | 8 | 67 | −59 |
| 0 → 3 (même décodeur) | 131 | 20 | +111 |

**Lecture.**

1. **Chaque niveau améliore la fidélité à la classe jusqu'au niveau 2** (81,7 → 92,2 → 98,7 %), et l'amélioration
   n'est pas qu'une moyenne : de 1 à 2, 73 images passent de ratée à réussie pour 8 dans l'autre sens.
2. **Le niveau 2 dépasse les vraies images au juge** (98,7 % contre 93,5 %) mais **sa FID est moins bonne que celle
   du GAN**. La cause est la guidance (section 3.2) : elle exagère les traits de chaque classe. Le juge mesure la
   fidélité à la classe, pas le réalisme, d'où l'importance de la FID et du test humain.
3. **Le GAN est stable** : D(x) et D(G(z)) se stabilisent vers 0,55 / 0,45 (spectral norm), l'entropie des
   prédictions vaut 1,00 et la diversité (23,1) est la plus proche du réel. Aucun effondrement de mode au niveau des
   classes. Ses défauts sont des artefacts de texture (section 4).
4. **Le niveau 3 confirme l'hypothèse de la fiche** : avec le même décodeur que le VAE, remplacer z ~ N(0, I) par une
   diffusion apprise dans l'espace latent gagne **11 points** de précision et **divise la FID par 1,9** (81,8 → 42,9),
   solde de +111 images. Les images restent floues : la netteté est bornée par le décodeur du VAE.
5. **La classe Chemise reste la plus dure partout** (44 % → 71 % → 91 % → 66 %), comme prévu dans la fiche ; elle
   n'est reconnue qu'à 74 % même sur les vraies images.

### 3.1 DDPM vs DDIM selon le nombre de pas (niveau 2, même checkpoint)

| Échantillonneur | Pas | Précision | FID | 100 images (GPU) |
|---|---|---|---|---|
| DDIM | 10 | 99,0 % | 77,9 | 0,12 s |
| DDIM (base) | 50 | 98,7 % | 70,0 | 0,59 s |
| DDIM | 100 | 98,7 % | 67,2 | 1,20 s |
| DDPM | 50 | 99,5 % | 91,7 | 0,64 s |
| DDPM | 1 000 | 99,8 % | 87,3 | 12,3 s |

Figure `report/steps_curve.png`. Le DDIM déterministe garde la même précision avec **10 pas, 100× moins qu'un DDPM
d'origine**, et obtient une meilleure FID que le DDPM à nombre de pas égal (70 contre 92 à 50 pas). Passer de 50 à
100 pas DDIM ne gagne presque rien (cas par cas : 1 améliorée, 1 dégradée). Au niveau 3, même constat à plus petite
échelle (FID 50,6 à 10 pas, 42,9 à 50, 42,1 à 100).

### 3.2 Effet de la guidance (niveau 2, même checkpoint, seul w change)

| Guidance | Précision | FID | Diversité | Luminosité moyenne | Pixels saturés |
|---|---|---|---|---|---|
| Vraies images | 93,5 % | 5,4 | 24,8 | 72,2 | 1,2 % |
| w = 0 (sans guidance) | 84,9 % | **21,4** | 24,1 | 75,4 | 1,3 % |
| w = 2 (base) | 98,7 % | 70,0 | 20,9 | 88,7 | 3,4 % |
| w = 4 | **100 %** | 137,7 | 20,7 | 94,2 | 4,7 % |

La guidance échange **réalisme contre fidélité à la classe**, de façon monotone : sans guidance, la luminosité et
la diversité sont celles du réel ; plus w augmente, plus les images s'éclaircissent et se ressemblent. Cas par cas,
couper la guidance dégrade 142 images et n'en améliore que 4.

### 3.3 Critères de la fiche de thème

| Critère | Mesuré | Atteint |
|---|---|---|
| Niveau 2 : précision du juge ≥ 85 % | 98,7 % | oui |
| Niveau 2 : 10/10 classes couvertes | 10/10 | oui |
| Niveau 2 : FID ≤ ½ FID du niveau 0 | rapport 0,86 | **non** |
| Niveau 3 : génération ≥ 5× plus rapide que le niveau 2 | 7,5× (GPU), 90× (CPU) | oui |
| Niveau 3 : précision du juge à ± 5 points du niveau 2 | −5,9 points | **non** |
| Test humain : détection ≤ 65 % au meilleur niveau | *à compléter* | |

Le critère FID est manqué **à cause de la guidance** choisie comme variante de base avant les mesures (w = 2) : la
même diffusion sans guidance donne un rapport de 0,26. Nous gardons la base fixée par le protocole et rapportons
l'échec. Le niveau 3 manque son critère de précision de 0,9 point mais a une meilleure FID que le niveau 2 (42,9
contre 70,0).

### 3.4 Test humain à l'aveugle

*À compléter* : 48 images mélangées (6 par niveau, 24 réelles, `outputs/human_test/mix/`), ≥ 10 participants,
taux de détection par niveau = ½ (images du niveau repérées comme générées + vraies images reconnues), 50 % =
indiscernable. `python human_test.py score-mix codes.txt`.

## 4. Analyse d'erreurs

Sept erreurs commentées par niveau (`report/errors.md`, images dans `outputs/level*_base/errors.png`).

- **Niveau 0, VAE (183 erreurs).** Le flou efface les détails qui séparent les hauts : Manteau → Pull (38) et
  Chemise → Pull (33) dominent ; les sandales sont « remplies » et deviennent des bottines ou des baskets. Les
  erreurs les plus nettes sont faites avec une forte confiance (les 20 premières ≥ 0,92) : ce sont des images
  moyennes d'une autre classe plutôt que des images ambiguës.
- **Niveau 1, GAN (78 erreurs).** Images nettes mais parfois de la mauvaise classe (Chemise → T-shirt à 100 % de
  confiance, Bottine → Basket) : pour certaines graines, le générateur ignore la condition. Second type d'erreur :
  **artefacts de texture** (damiers, taches) absents du réel.
- **Niveau 2, diffusion (13 erreurs).** Presque toutes sur les hauts, avec une **faible confiance** (0,47 à 0,86) :
  cas limites, souvent ambigus même pour un humain. La guidance éclaircit les images et efface col et boutons
  (vérifié en comparant les mêmes graines à w = 0, 2 et 4). Seul échec hors hauts : un sac taché de noir, défaut déjà
  présent sans guidance.
- **Niveau 3, diffusion latente (72 erreurs).** Mêmes défauts que le niveau 0 (même décodeur : sandales remplies,
  flou), plus une **concentration sur le mode dominant** : Chemise → T-shirt passe de 10 erreurs au niveau 0 à 23.
  Un cas extrême : un latent atypique décodé en sac pour la condition T-shirt.

## 5. Limites

- **Le juge est à la fois critère et instrument** : un générateur peut « plaire au juge » sans être réaliste, comme
  le montre la guidance. La FID et le test humain corrigent en partie ce biais.
- **FID dans l'espace du juge (128 dimensions)**, calculée sur 1 000 images contre 10 000 réelles : fiable pour
  comparer nos niveaux, pas avec les FID publiées (Inception).
- **Une seule graine d'entraînement par niveau** : la variance due à l'entraînement n'est pas mesurée ; seuls les
  intervalles de confiance sur les 1 000 images le sont.
- **Entraînement sur GPU** (T4, Colab) plutôt que sur portable ; le budget de 30 min n'a été atteint par aucun
  niveau. Sur CPU, seule la génération a été mesurée : le niveau 2 y coûte 6,7 s pour 100 images, contre 0,07 s au
  niveau 3.
- **28×28 en niveaux de gris** : les écarts de qualité visibles ici (texture, netteté) seraient plus marqués en
  couleur et en haute résolution.

## 6. Usage des assistants IA

*À compléter (obligatoire selon le sujet, §4) : outil, pour quoi, à quel endroit.*
