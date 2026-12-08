# Fiche modèle : risque de rendez-vous non honoré

- Modèle : noshow-model, version 1, alias champion (run xgb_n100_d7_lr0.05)
- Pipeline : OneHotEncoder + XGBoost 2.1.4 (scikit-learn 1.9.1), suivi MLflow, données versionnées DVC
- Données : Medical Appointment No Shows (Brésil, avril à juin 2016), 110 527 rendez-vous, 14 variables

## Usage prévu
Aider un centre d'imagerie à choisir quels patients relancer (SMS ou appel) avant le rendez-vous.
Le modèle signale, une personne décide. Aucune décision automatique, aucun refus de rendez-vous.

## Hors usage
Refuser ou déprioriser un patient, sanctionner un absent, évaluer un patient individuellement.

## Performance (jeu de test temporel, seuil 0,11 choisi sur la validation)
- PR-AUC 0,327 (référence 0,184), recall 0,944, précision 0,258
- Coût attendu 1001 contre 1352 pour "relancer tout le monde" (-26 %)
- Le seuil bas signale environ 2 patients sur 3 : c'est le résultat du ratio de coûts 10 pour 1
  et d'un signal modeste. Le gain vient surtout de ne pas relancer les rendez-vous pris le jour même.

## Équité (test)
| Groupe | Recall | Écart max |
|---|---|---|
| Sexe (F / M) | 0,944 / 0,946 | 0,002 |
| Âge (0-17, 18-39, 40-64, 65+) | 0,947 / 0,956 / 0,932 / 0,936 | 0,024 |
| Délai de réservation (0-2 j, 3-7 j, 8-30 j, >30 j) | 0,709 / 1,000 / 1,000 / 0,994 | 0,291 |

- Sexe et âge : écarts faibles. Les 65 ans et plus reçoivent plus de relances inutiles (précision 0,183).
- Le délai de réservation n'est pas un groupe protégé mais le facteur métier principal : les rendez-vous
  pris pour le jour même ont 7,9 % de no-show contre 22 à 31 % au-delà. Écart rapporté, non corrigé.

## Limites
- Données brésiliennes de 2016 sur environ 6 semaines : aucune preuve de transfert à un centre marocain.
- Signal modeste (PR-AUC 0,33) : le modèle ne prédit pas des cas individuels, il classe des risques.
- Le taux de no-show varie dans le temps (0,184 sur le test contre 0,20 global) : surveillance nécessaire.
- Modèle sérialisé en cloudpickle : à ne charger que depuis ce registre de confiance.

## Données personnelles (loi 09-08)
Variables utilisées : âge, sexe, quartier, délais, indicateurs de santé (hypertension, diabète...).
Les identifiants (PatientId, AppointmentID) sont exclus du modèle.
Avant tout usage réel : finalité définie, minimisation (retirer le quartier si inutile),
base légale ou consentement, durée de conservation, formalités auprès de la CNDP. À valider avec le DPO.
- **Pas de décision automatisée** : le modèle propose, le secrétariat décide (revue humaine).
- **Équité** : performances mesurées par sexe, tranche d'âge et délai de prise de rendez-vous (voir `docs/explicabilite/equite.csv`).
- **Sécurité** : clé d'API, conteneur non-root, aucune donnée patient stockée par l'API.

## Maintenance
Réentraînement si dérive détectée (voir surveillance), retour arrière par changement d'alias dans le registre.