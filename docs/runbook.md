# Runbook: monitoring, réentraînement, rollback

## 1. Surveillance
`python src/monitor.py` calcule le PSI par variable et sur le score du modèle (référence = données d'entraînement, fenêtre = données récentes). Le `weekday` est exclu (variable de calendrier, non comparable sur une fenêtre courte).

| PSI | Statut | Action |
|---|---|---|
| < 0.1 | ok | aucune |
| 0.1 – 0.2 | surveillance | revue hebdomadaire |
| ≥ 0.2 | ALERTE | réentraînement (section 2) |

Sortie : `monitoring/report.json`; code retour 2 en cas d'alerte (utilisé par Node-RED).

## 2. Réentraînement
1. Ajouter les nouvelles données, `dvc repro`.
2. `python src/register.py` → nouvelle version candidate dans le registre.
3. Validation avant promotion : coût ≤ 80 % de la référence, PR-AUC ≥ 0.284, écart de rappel < 10 points entre groupes (sexe, âge), `pytest` vert.
4. Si validé : `python src/export_model.py`, `docker build -t noshow-api:<version> .`, redéployer.
5. Sinon : garder le champion actuel.

## 3. Rollback (cible : < 10 minutes)
1. `python src/rollback.py` (liste les versions) puis `python src/rollback.py <version_précédente>`.
2. `python src/export_model.py`
3. `docker build -t noshow-api:<version> .`
4. `docker rm -f noshow-api && docker run -d --name noshow-api -p 8001:8000 -e API_KEY=<clé> noshow-api:<version>`
5. Vérifier `GET /health` et un `POST /predict`.
Le rollback ne touche que l'alias `champion` du registre MLflow : aucun réentraînement nécessaire.

## 4. Responsabilités
Alerte reçue → data scientist de garde → décision de réentraîner ou de rollback sous 24 h.