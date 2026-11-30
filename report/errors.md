# Analyse d'erreurs (au moins 5 par niveau)

Commentaires saisis dans la colonne `commentaire` de `outputs/<niveau>_<variante>/errors.csv`.

## Niveau 0 / base : 7 erreur(s) commentée(s)
- #450 (graine 1616479125) : Manteau → Pull (confiance 0.994). Silhouette floue à manches longues, sans fermeture ni col visibles : le flou du VAE efface les détails qui séparent un manteau d'un pull (38 erreurs Manteau → Pull, la paire la plus fréquente).
- #417 (graine 2068558337) : Manteau → Pull (confiance 0.994). Même cas que #450 : le décodeur produit le « haut à manches longues moyen », à mi-chemin entre manteau et pull.
- #593 (graine 204462561) : Sandale → Bottine (confiance 0.991). La sandale est remplie : les jours et lanières disparaissent, l'image devient une chaussure montante fermée. Le VAE moyenne les détails fins.
- #18 (graine 780495297) : T-shirt → Robe (confiance 0.973). Silhouette étroite et allongée, texture granuleuse : la graine tombe entre les régions T-shirt et Robe de l'espace latent.
- #666 (graine 995208141) : Chemise → Pull (confiance 0.961). Chemise sans col ni boutonnage lisibles : il ne reste qu'un haut à manches longues, classé Pull (33 erreurs Chemise → Pull).
- #562 (graine 168264991) : Sandale → Basket (confiance 0.936). Sandale basse et pleine, lanières effacées : classée Basket. Même défaut de flou que #593.
- #320 (graine 430635564) : Robe → T-shirt (confiance 0.929). Robe courte et large avec des manches : forme de T-shirt. Le conditionnement de classe n'arrive pas à imposer la longueur de la robe.

## Niveau 1 / base : 7 erreur(s) commentée(s)
- #622 (graine 545380359) : Chemise → T-shirt (confiance 1.000). Image nette d'un T-shirt (juge sûr à 100 %) pour la condition Chemise : le GAN produit une forme réaliste mais d'une autre classe. Chemise est déjà ambiguë dans le réel (74 % de précision du juge).
- #289 (graine 1591531113) : Pull → Manteau (confiance 0.988). Pull avec un motif vertical au centre, qui ressemble à une fermeture éclair : classé Manteau.
- #998 (graine 163971055) : Bottine → Basket (confiance 0.947). Chaussure basse à lacets générée pour la condition Bottine : le générateur ignore la condition pour cette graine.
- #445 (graine 253080094) : Manteau → Pull (confiance 0.929). Manteau à texture marbrée incohérente, sans structure de fermeture : classé Pull.
- #656 (graine 658457932) : Chemise → Manteau (confiance 0.920). Chemise à manches longues proche d'un manteau ouvert : confusion Chemise / Manteau (12 erreurs), autre facette de l'ambiguïté de la classe Chemise.
- #680 (graine 171429352) : Chemise → T-shirt (confiance 0.892). Texture en damier très contrastée sur un T-shirt : artefacts haute fréquence typiques du GAN (motifs absents du réel).
- #679 (graine 64829236) : Chemise → T-shirt (confiance 0.845). Taches claires et sombres incohérentes sur un haut à manches courtes : même type d'artefact que #680.

## Niveau 2 / base : 7 erreur(s) commentée(s)
- #672 (graine 817536694) : Chemise → Manteau (confiance 0.857). Chemise longue à manches longues avec rayures verticales : forme de manteau. Ambiguïté réelle de la classe Chemise ; le juge hésite (85 %).
- #290 (graine 275617401) : Pull → Manteau (confiance 0.818). Pull avec une ouverture centrale suggérée : classé Manteau (82 %). Confusion vraisemblable même pour un humain.
- #656 (graine 658457932) : Chemise → T-shirt (confiance 0.764). Chemise à manches courtes presque blanche, sans col ni boutons visibles : il reste un T-shirt. La guidance éclaircit cette image (pixels saturés : 0 % en w=0, 3 % en w=2, 9 % en w=4) et efface les détails.
- #484 (graine 1191358253) : Manteau → Pull (confiance 0.715). Manteau presque uniformément blanc, sans fermeture visible. La même graine sans guidance (w=0) est aussi blanche : ce n'est pas un effet de la guidance mais un mode « vêtement blanc uni », où rien ne distingue un manteau d'un pull.
- #258 (graine 309785859) : Pull → Manteau (confiance 0.679). Pull avec de larges taches noires, classé Manteau avec une faible confiance (68 %). Avec la même graine en w=4, les taches disparaissent et on obtient un pull propre.
- #833 (graine 1597598036) : Sac → T-shirt (confiance 0.558). Sac carré parsemé de taches noires : seul échec hors des hauts. Les taches existent déjà sans guidance (w=0) : c'est un défaut du modèle pour cette graine, pas de la guidance.
- #698 (graine 1291457765) : Chemise → Robe (confiance 0.466). Chemise à texture rayée et bas évasé : classée Robe, avec une confiance de 47 % seulement. Au niveau 2, les erreurs restantes sont des cas limites (confiance 0,47 à 0,86), contre ≥ 0,9 aux niveaux 0, 1 et 3.

## Niveau 2 / ddim10 : 0 erreur(s) commentée(s)

## Niveau 2 / ddim100 : 0 erreur(s) commentée(s)

## Niveau 2 / ddpm1000 : 0 erreur(s) commentée(s)

## Niveau 2 / ddpm50 : 0 erreur(s) commentée(s)

## Niveau 2 / w0 : 0 erreur(s) commentée(s)

## Niveau 2 / w4 : 0 erreur(s) commentée(s)

## Niveau 3 / base : 7 erreur(s) commentée(s)
- #86 (graine 1546713089) : T-shirt → Sac (confiance 0.999). Forme rectangulaire sans manches générée pour T-shirt (juge sûr à 99,9 % que c'est un sac) : le débruiteur a produit un latent atypique, que le décodeur traduit en sac malgré la condition T-shirt.
- #565 (graine 1799795909) : Sandale → Bottine (confiance 0.999). Sandale remplie et montante : même défaut qu'au niveau 0, puisque c'est le même décodeur (Sandale → Bottine : 7 erreurs).
- #651 (graine 196710625) : Chemise → T-shirt (confiance 0.997). Chemise floue à manches courtes, très « prototype » : la diffusion latente se concentre sur le haut à manches courtes le plus fréquent (Chemise → T-shirt : 23 erreurs, contre 10 au niveau 0).
- #592 (graine 615143856) : Sandale → Bottine (confiance 0.994). Tige haute avec talon pour la condition Sandale : le décodeur du VAE ne sait pas rendre les lanières ajourées.
- #68 (graine 1849730517) : T-shirt → Pull (confiance 0.971). T-shirt avec des manches longues : classé Pull. Le latent choisi par la diffusion correspond à un autre style de haut.
- #543 (graine 1222669951) : Sandale → Basket (confiance 0.934). Sandale basse et pleine : classée Basket. Même limite du décodeur que #565.
- #605 (graine 274584447) : Chemise → Pull (confiance 0.925). Chemise à manches longues sans col visible : classée Pull, comme au niveau 0 (#666). Le flou du décodeur reste le facteur limitant du niveau 3.

## Niveau 3 / ddim10 : 0 erreur(s) commentée(s)

## Niveau 3 / ddim100 : 0 erreur(s) commentée(s)

## Niveau 3 / ddpm1000 : 0 erreur(s) commentée(s)

## Niveau 3 / ddpm50 : 0 erreur(s) commentée(s)

## Niveau 3 / w0 : 0 erreur(s) commentée(s)

## Niveau 3 / w4 : 0 erreur(s) commentée(s)
