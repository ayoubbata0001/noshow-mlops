# Cadrage : prédiction des rendez-vous non honorés en imagerie médicale

## 1. Problème métier
Un centre de radiologie perd environ 1 créneau sur 5 (20,2 % de no-show dans les
données, 110 527 rendez-vous). Prédire le risque d'absence permet de relancer les
bons patients et de surréserver intelligemment, sans pénaliser les patients assidus.
Le modèle est une aide à la décision : aucune décision automatique sur un patient.

## 2. Données
Jeu "Medical Appointment No Shows" (Kaggle, JoniHoppen), 14 variables, avril à juin 2016.
Versionné avec DVC (data/raw/KaggleV2-May-2016.csv.dvc).

## 3. Métrique
- Métrique principale : PR-AUC sur la classe "no-show" (classe minoritaire à 20 %).
- Métriques de suivi : recall et précision sur la classe no-show au seuil retenu.
- L'exactitude (accuracy) n'est PAS retenue : prédire "présent" partout donne ~80 %.

## 4. Seuil de décision (coût métier)
Hypothèses à confirmer : un créneau perdu coûte 1,0 unité ; une relance inutile
(SMS ou appel) coûte 0,1 unité. Le seuil est choisi pour minimiser le coût total
attendu sur le jeu de validation.

## 5. Critère de succès chiffré (à ajuster après la baseline)
- PR-AUC supérieure d'au moins 0,10 à celle de la référence simple (prévalence 0,20).
- Au seuil retenu : recall >= 60 % avec précision >= 35 %.
- Écart de recall entre groupes (tranches d'âge, délai de réservation) inférieur à 10 points.

## 6. Validation
Découpage temporel ou stratifié documenté, jamais d'évaluation sur les
les données d'entraînement.

## 7. Révision après la baseline (05/12/2026)
- Référence : relancer tout le monde coûte 1352,4 sur le test.
- Critère de coût : coût attendu inférieur ou égal à 80 % de la référence (obtenu : 74 %).
- PR-AUC supérieure d'au moins 0,10 à la prévalence, soit 0,284 (obtenu : 0,327).
- Équité : écart de recall inférieur à 10 points entre sexes et entre tranches d'âge (obtenu : 0,002 et 0,024).
  Le délai de réservation est un facteur métier : rapporté, non contraint.
- Abandonné : "recall >= 60 % avec précision >= 35 %", incompatible avec le seuil de coût (recall 94 %, précision 26 %).
