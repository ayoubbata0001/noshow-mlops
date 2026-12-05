# AutoML contre référence simple

Protocole : découpage temporel 70/15/15 (jamais aléatoire), seuil choisi sur la validation
en minimisant le coût (créneau perdu = 1,0 ; relance inutile = 0,1). Résultats sur le test.

| Modèle | PR-AUC val | PR-AUC test | Recall test | Précision test | Coût test |
|---|---|---|---|---|---|
| Référence simple (prévalence = relancer tout le monde) | 0,184 | 0,184 | 1,000 | 0,184 | 1352,4 |
| Régression logistique (C=1) | 0,277 | 0,292 | 0,967 | 0,196 | 1316,1 |
| XGBoost réglé à la main (champion) | 0,319 | 0,327 | 0,944 | 0,258 | 1001,2 |
| AutoML FLAML (120 s, métrique AP) | 0,322 | 0,330 | 0,947 | 0,257 | 997,9 |

## Commentaire
1. La référence simple n'est pas "ne rien faire" : au seuil optimal elle relance tout le monde
   (coût 1352). C'est la politique à battre.
2. La régression logistique ne gagne que 2,7 % de coût. Le signal est non linéaire
   (le délai de réservation domine).
3. XGBoost réduit le coût de 26 %.
4. L'AutoML gagne 0,003 de PR-AUC et 3 unités de coût (0,3 %) : écart dans le bruit. Il a lui aussi
   retenu XGBoost. Le plafond vient donc des variables disponibles, pas du choix du modèle.
5. Décision : on garde le XGBoost réglé à la main (mêmes performances, pipeline sklearn simple,
   enregistré au registre sous l'alias champion). L'AutoML sert de contrôle de robustesse.

Limites : une seule coupure temporelle, 120 s de budget de recherche, pas d'intervalle de confiance.
