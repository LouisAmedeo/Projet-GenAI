# Atelier de vêtements génératif : du VAE à la diffusion latente

Antoine Ferrer · Louis Amedeo · IA Générative, Data&IA App · Dr Issam Falih · décembre 2026

> **En bref.** Quatre générateurs conditionnés par classe sur Fashion-MNIST, mesurés avec le même protocole. La
> diffusion guidée (niveau 2) est la plus fidèle à la classe (98,7 % au juge) et la mieux notée au test humain
> (48 %, indiscernable du réel), mais le GAN (niveau 1) a la meilleure FID. La diffusion latente (niveau 3) est
> 7,5× plus rapide que le niveau 2 et divise par 1,9 la FID du VAE dont elle réutilise le décodeur. Tous les
> chiffres sont recalculés par `python eval.py`.

## 1. Problème

Une équipe e-commerce veut des **vignettes de vêtements à la demande, par catégorie** (« 16 bottines »,
« 16 chemises »), pour maquetter un catalogue ou enrichir un jeu d'entraînement.

- **Données** : Fashion-MNIST (Zalando Research, licence MIT), 60 000 images d'entraînement, 28×28 en niveaux de
  gris, 10 classes équilibrées, aucune donnée personnelle.
- **Question** : que rapporte chaque niveau, mesuré avec un protocole identique, et à quel coût ?

## 2. Protocole (figé le 30/11/2026, avant le niveau 1)

| Niveau | Modèle | Ce qui change par rapport au niveau précédent |
|---|---|---|
| 0 | VAE conditionnel | référence |
| 1 | GAN conditionnel (discriminateur à projection, spectral norm) | la famille de modèle |
| 2 | Diffusion conditionnelle + guidance sans classifieur (w = 2, DDIM 50 pas) | la famille de modèle |
| 3 | Diffusion latente sur le VAE du niveau 0 | l'espace seulement : 784 pixels → 16 dimensions latentes |

- **Mêmes conditions pour tous** : mêmes données, même taille, mêmes classes. **1 000 images par niveau** (100 par
  classe), avec **une graine fixée par image** (`protocol/seeds.json`) : le bruit de départ d'une image ne dépend
  que de sa graine, ce qui permet de comparer les niveaux **image par image**.
- **Un seul juge** : un petit CNN entraîné une fois sur les vraies images, puis gelé (91,6 % sur les 10 000 images
  de test). Ses features (128 dimensions) servent aussi à la FID et à la diversité.
- **Métriques** : précision du juge (IC à 95 %), couverture (classes reconnues dans au moins 50 % des cas),
  entropie des prédictions, diversité intra-classe, luminosité, **FID dans l'espace du juge** (comparable entre nos
  niveaux, pas avec la littérature, qui utilise Inception), test humain à l'aveugle, coût.
- **Matériel** : entraînements sur GPU T4 (Colab gratuit), 30 min maximum chacun. Le protocole a aussi été
  **entièrement rejoué sur un portable sans GPU** (§ 3.5).
- **Écrits sans framework** : perte du VAE (BCE stable + KL), pertes du GAN, planning de bruit, bruitage
  q(x_t | x_0), échantillonneur DDIM généralisé (η = 0 : DDIM, η = 1 : DDPM), guidance sans classifieur, FID.
- **Reproductibilité** : `eval.py` recalcule tous les chiffres à partir des images générées
  (`outputs/*/samples.pt`) ; `results.csv` garde une ligne par mesure, avec sa date et sa graine.

## 3. Résultats

### 3.1 Du niveau 0 au niveau 3

| | Précision du juge | Couverture | FID ↓ | Diversité | Entraînement | 100 images (GPU / CPU) |
|---|---|---|---|---|---|---|
| Vraies images (borne) | 93,5 % ± 1,5 | 10/10 | 5,4 | 24,8 | – | – |
| **0 · VAE** | 81,7 % ± 2,4 | 9/10 | 81,8 | 20,5 | 70 s | 0,005 s / 0,01 s |
| **1 · GAN** | 92,2 % ± 1,7 | 10/10 | **14,2** | 23,1 | 948 s | 0,006 s / 0,01 s |
| **2 · Diffusion + guidance** | **98,7 % ± 0,7** | 10/10 | 70,0 | 20,9 | 1 538 s | 0,59 s / 6,74 s |
| **3 · Diffusion latente** | 92,8 % ± 1,6 | 10/10 | 42,9 | 20,4 | 427 s + VAE | 0,08 s / 0,07 s |

<!-- figure: conditions.png -->

**Cas par cas** (mêmes graines ; une image est réussie si le juge reconnaît la classe demandée) :

| De → vers | Images améliorées | Images dégradées | Solde |
|---|---|---|---|
| 0 → 1 | 154 | 49 | +105 |
| 1 → 2 | 73 | 8 | +65 |
| 2 → 3 | 8 | 67 | −59 |
| 0 → 3 (même décodeur) | 131 | 20 | +111 |

**Ce qu'il faut retenir**

1. **La fidélité à la classe progresse jusqu'au niveau 2** (81,7 → 92,2 → 98,7 %), et pas seulement en moyenne :
   de 1 à 2, 73 images passent de ratée à réussie, et 8 seulement dans l'autre sens.
2. **Le meilleur au juge n'est pas le plus réaliste.** Le niveau 2 dépasse même les vraies images au juge (98,7 %
   contre 93,5 %), mais sa FID est près de 5 fois moins bonne que celle du GAN. En cause : la guidance (§ 3.3), qui
   exagère les traits de chaque classe.
3. **Le GAN est stable.** D(x) et D(G(z)) se stabilisent vers 0,55 / 0,45, toutes les classes sont produites à
   parts égales (entropie 1,00) et sa diversité (23,1) est la plus proche du réel : pas d'effondrement de mode.
   Ses défauts sont des textures (§ 4).
4. **Le niveau 3 confirme l'hypothèse de la fiche.** Avec le même décodeur que le VAE, tirer le latent par
   diffusion plutôt qu'au hasard gagne 11 points de précision et divise la FID par 1,9 (81,8 → 42,9). Les images
   restent floues : la netteté est bornée par le décodeur.
5. **La chemise reste la classe la plus dure** (44 → 71 → 91 → 66 %) : même sur les vraies images, le juge ne la
   reconnaît qu'à 74 %.

### 3.2 DDPM contre DDIM selon le nombre de pas (niveau 2, même modèle)

| Échantillonneur | Pas | Précision | FID | 100 images (GPU) |
|---|---|---|---|---|
| DDIM | 10 | 99,0 % | 77,9 | 0,12 s |
| **DDIM (base)** | **50** | 98,7 % | 70,0 | 0,59 s |
| DDIM | 100 | 98,7 % | 67,2 | 1,20 s |
| DDPM | 50 | 99,5 % | 91,7 | 0,64 s |
| DDPM | 1 000 | 99,8 % | 87,3 | 12,3 s |

Le DDIM garde la même précision avec **10 pas, soit 100× moins** qu'un DDPM d'origine, et sa FID est meilleure à
nombre de pas égal (70 contre 92 à 50 pas). Au-delà de 50 pas, le gain est négligeable : de 50 à 100 pas, une seule
image est améliorée et une seule dégradée. Même constat au niveau 3 (FID 50,6 à 10 pas, 42,9 à 50, 42,1 à 100).

<!-- figure: steps_curve.png -->

### 3.3 Effet de la guidance (niveau 2, même modèle, seul w change)

| Guidance | Précision | FID | Diversité | Luminosité moyenne | Pixels saturés |
|---|---|---|---|---|---|
| Vraies images | 93,5 % | 5,4 | 24,8 | 72,2 | 1,2 % |
| w = 0 (sans guidance) | 84,9 % | **21,4** | 24,1 | 75,4 | 1,3 % |
| **w = 2 (base)** | 98,7 % | 70,0 | 20,9 | 88,7 | 3,4 % |
| w = 4 | **100 %** | 137,7 | 20,7 | 94,2 | 4,7 % |

La guidance échange **le réalisme contre la fidélité à la classe**. Sans guidance, luminosité et diversité sont
celles du réel et la FID tombe à 21,4 ; plus w augmente, plus les images s'éclaircissent et se ressemblent. Cas par
cas, couper la guidance dégrade 142 images et n'en améliore que 4.

### 3.4 Test humain à l'aveugle

**Dispositif.** 48 images mélangées (6 par niveau et 24 vraies), dans le même ordre pour tous ; chaque participant
répond « Réelle » ou « Générée ». Le **taux de détection** d'un niveau vaut ½ × (part de ses images jugées générées
\+ part des vraies images jugées réelles) : **50 % = indiscernable du réel**. Ce calcul neutralise les participants
qui répondent trop souvent « Générée », ou trop souvent « Réelle ».

| Taux de détection | Niveau 0 | Niveau 1 | Niveau 2 | Niveau 3 |
|---|---|---|---|---|
| Couleurs d'origine, essai préliminaire (4 participants) | 47 % | 56 % | 45 % | 39 % |
| **Couleurs inversées, test principal (10 participants)** | 59 % | 62 % | **48 %** | 55 % |

**Pourquoi deux versions.** En couleurs d'origine, tous les niveaux étaient autour de 50 %, VAE flou compris : à
28×28 sur fond noir, l'œil ne distingue rien. Nous avons donc montré les mêmes images en **couleurs inversées**
(vêtement noir sur fond blanc, même transformation pour les vraies et les générées ; décision datée dans
`protocol/PROTOCOLE.md`).

**Lecture.** Les textures du GAN (62 %) et le flou du VAE (59 %) sont repérés, le niveau 3 l'est à peine (55 %) et
la diffusion guidée passe pour réelle (48 %). Avec 60 réponses par niveau, seul l'écart entre le niveau 2 et les
niveaux 0 et 1 dépasse nettement le bruit (images jugées générées : 33 % contre 57 et 62 %).

### 3.5 Même protocole sur portable, sans GPU (`runs/cpu_portable/`)

Mêmes code, graines et juge ; seul le matériel change : le CPU d'un portable (4 threads), 30 min maximum par niveau.
`GENAI_RUN=runs/cpu_portable python eval.py` recalcule ces chiffres.

| Niveau | Epochs (GPU / portable) | Durée sur portable | Précision (GPU / portable) | FID (GPU / portable) |
|---|---|---|---|---|
| 0 · VAE | 30 / 30 | 9 min | 81,7 / 81,8 % | 81,8 / 87,7 |
| 1 · GAN | 100 / **20** | 30 min (budget) | 92,2 / 92,1 % | **14,2 / 22,0** |
| 2 · Diffusion, w = 2 | 100 / **15** | 30 min (budget) | 98,7 / 99,3 % | 70,0 / 63,4 |
| 2 · Diffusion, w = 0 | même modèle | – | 84,9 / 80,0 % | **21,4 / 45,4** |
| 3 · Diffusion latente | 300 / 300 | 23 min | 92,8 / 92,3 % | 42,9 / 60,4 |

Le protocole **tient dans le budget sans GPU** : tous les niveaux s'entraînent en 30 min et gardent la même
précision du juge. Le GPU apporte surtout **plus d'epochs** (5 à 7× pour le GAN et la diffusion), ce qui se voit sur
la FID : 22 → 14 pour le GAN, 45 → 21 pour la diffusion sans guidance. À w = 2, le portable a même une meilleure
FID : la guidance pousse d'autant plus fort que le modèle est entraîné. Sur portable, 100 images coûtent 5,2 s au
niveau 2 contre 0,18 s au niveau 3 (29× plus rapide).

### 3.6 Critères de la fiche de thème

| Critère | Mesuré | Atteint |
|---|---|---|
| Niveau 2 : précision du juge ≥ 85 % | 98,7 % | oui |
| Niveau 2 : 10/10 classes couvertes | 10/10 | oui |
| Niveau 2 : FID ≤ ½ FID du niveau 0 | rapport 0,86 | **non** |
| Niveau 3 : génération ≥ 5× plus rapide que le niveau 2 | 7,5× (GPU), 90× (CPU) | oui |
| Niveau 3 : précision du juge à ± 5 points du niveau 2 | −5,9 points | **non** |
| Test humain : détection ≤ 65 % au meilleur niveau | 48 % (niveau 2, 10 participants) | oui |

**Quatre critères sur six sont atteints.** Le critère FID est manqué à cause de la guidance (w = 2), choisie comme
base avant les mesures : sans guidance, le rapport serait de 0,26. Nous gardons la base fixée par le protocole et
rapportons l'échec. Le niveau 3 manque son critère de précision de 0,9 point, mais sa FID est meilleure que celle du
niveau 2 (42,9 contre 70,0).

## 4. Analyse d'erreurs

Sept erreurs commentées par niveau (`report/errors.md`, images dans `outputs/level*_base/errors.png`).

- **Niveau 0 · VAE (183 erreurs sur 1 000).** Le flou efface les détails qui distinguent les hauts : Manteau → Pull
  (38) et Chemise → Pull (33) dominent ; les sandales sont « remplies » et deviennent des bottines ou des baskets.
  Ces erreurs sont commises avec une forte confiance (≥ 0,92 pour les 20 premières) : ce sont des images
  « moyennes » d'une autre classe, pas des images ambiguës.
- **Niveau 1 · GAN (78 erreurs).** Images nettes mais parfois de la mauvaise classe (Chemise → T-shirt à 100 % de
  confiance, Bottine → Basket) : pour certaines graines, le générateur ignore la condition. Autre défaut : des
  **textures** (damiers, taches) absentes du réel.
- **Niveau 2 · Diffusion (13 erreurs).** Presque toutes sur les hauts, avec une **faible confiance** (0,47 à 0,86) :
  des cas limites, souvent ambigus même pour un humain. La guidance éclaircit les images et efface col et boutons
  (vérifié sur les mêmes graines à w = 0, 2 et 4). Seul échec hors hauts : un sac taché de noir, déjà présent sans
  guidance.
- **Niveau 3 · Diffusion latente (72 erreurs).** Mêmes défauts que le VAE, dont il réutilise le décodeur (flou,
  sandales remplies), plus une **concentration sur le mode dominant** : Chemise → T-shirt passe de 10 erreurs au
  niveau 0 à 23.

## 5. Limites

- **Le juge est à la fois critère et instrument** : un générateur peut lui plaire sans être réaliste, comme le
  montre la guidance. La FID et le test humain corrigent en partie ce biais.
- **FID dans l'espace du juge** (128 dimensions, 1 000 images contre 10 000 réelles) : fiable pour comparer nos
  niveaux, pas avec les FID publiées.
- **Une seule graine d'entraînement par niveau.** Le run portable donne un ordre de grandeur de la variance : à
  nombre d'epochs égal, la FID du VAE passe de 81,8 à 87,7, et celle du niveau 3, qui en hérite, de 42,9 à 60,4.
  Des écarts de cet ordre ne doivent pas être sur-interprétés ; ceux de 0 → 1 et de 1 → 2 sont bien plus grands.
- **Résultats principaux sur GPU**, au-delà du budget « 30 min sur portable » du sujet ; le run portable (§ 3.5)
  montre que le protocole tient dans ce budget, avec des modèles moins entraînés.
- **Test humain peu sensible** : les couleurs d'origine ne permettent aucune distinction, la version inversée a été
  choisie après coup (journal du protocole), et 6 images par niveau laissent des taux incertains.
- **28×28 en niveaux de gris** : les écarts de netteté et de texture seraient plus marqués en couleur et en haute
  résolution.

## 6. Usage des assistants IA

Nous avons utilisé **Claude (Claude Code, Anthropic)** tout au long du projet, en alternance avec notre propre travail.

- **Modèles des niveaux 0 à 3** (`src/levels/`, `src/diffusion.py`) : écrits par nous à partir des TP et du cours
  (VAE, GAN, diffusion), puis adaptés au conditionnement par classe. Claude nous a aidés quand nous bloquions, par
  exemple sur un GAN qui ne convergeait pas ou sur une erreur dans la perte du VAE.
- **Code d'exécution et d'évaluation** (`eval.py`, `run_all.py`, `human_test.py`, `colab.ipynb`, scripts des PDF) :
  écrit en grande partie avec Claude à partir de nos spécifications, puis relu et exécuté par nous.
- **Rapport et vidéo** : aide à la rédaction, à la reformulation et à la mise en page.
- **Décidé par l'équipe** : thème et données, protocole et graines figés avant le niveau 1, critères de réussite,
  choix des quatre niveaux et des variantes (un seul changement à la fois), passage du test humain en couleurs
  inversées, interprétation des résultats et des erreurs.
- **Contrôle** : chaque chiffre du rapport est recalculé par `eval.py` à partir des images générées.
