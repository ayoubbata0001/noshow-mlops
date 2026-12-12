# Prédire les rendez-vous non honorés en imagerie médicale

Projet MLOps (cours « Déploiement d'applications intelligentes », EMSI) : chaîne complète, du cadrage à la surveillance.
Dépôt : https://github.com/ayoubbata0001/noshow-mlops

## Problème
Un centre de radiologie perd environ un créneau sur cinq à cause de patients absents. Le modèle estime le risque d'absence pour **aider le secrétariat à choisir qui relancer** ; la décision reste humaine (aucune décision automatique).

- Données : « Medical Appointment No Shows » (Kaggle, ~110 000 rendez-vous, Brésil 2016), versionnées avec DVC.
- Métrique principale : **PR-AUC** (l'exactitude est trompeuse : prédire « présent » partout donne ~80 %).
- Seuil de décision justifié par un **coût métier** : créneau perdu = 1.0, relance inutile = 0.1 → seuil 0.11.
- Découpage **temporel** 70/15/15 (jamais aléatoire).

Détails : `docs/cadrage.md`.

## Résultats (jeu de test)
| Modèle | Coût | PR-AUC |
|---|---|---|
| Référence (prior) | 1352.4 | 0.184 |
| Régression logistique | 1316.1 | 0.292 |
| **XGBoost (champion)** | **1001.2** | **0.327** |
| AutoML (FLAML) | 997.9 | 0.330 |

Le champion réduit le coût de 26 % par rapport à la référence (critères : ≤ 80 %, PR-AUC ≥ 0.284 : atteints). Équité : écart de rappel < 10 points entre sexes et tranches d'âge (`docs/explicabilite/equite.csv`).

## Architecture
```mermaid
flowchart TD
  K["CSV Kaggle"] -->|"dvc add"| R["data/raw"]
  R -->|"dvc repro : prepare"| P["data/processed (parquet)"]
  P -->|"train.py : 17 runs"| M["MLflow : runs + registry"]
  P --> A["automl.py (FLAML)"]
  A --> M
  M -->|"register.py : alias champion"| G["noshow-model champion"]
  RB["rollback.py"] -.-> G
  G -->|"export_model.py"| C["models/champion"]
  C --> D["Docker : API FastAPI"]
  D -->|"POST /predict"| U["Interface Streamlit"]
  P --> MON["monitor.py : PSI"]
  C --> MON
  MON -->|"report.json"| N["Alerte (Node-RED)"]
```

## Reproduire (pas à pas)
Prérequis : Python 3.11, Docker, Git.

```bash
git clone https://github.com/ayoubbata0001/noshow-mlops.git
cd noshow-mlops
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Télécharger `KaggleV2-May-2016.csv` (Kaggle : « Medical Appointment No Shows ») dans `data/raw/`, puis :
```bash
dvc status          # vérifie que le fichier correspond au hash versionné
bash scripts/run_all.sh
```
`run_all.sh` enchaîne : `dvc repro --force` (prepare, train, 17 runs MLflow) → AutoML → registre + alias `champion` → explicabilité → export du modèle → tests → build Docker.

Ensuite :
```bash
docker run -d --name noshow-api -p 8001:8000 -e API_KEY=dev-key noshow-api:1.0
curl http://127.0.0.1:8001/health
streamlit run app/streamlit_app.py                   # interface (API_URL, API_KEY en variables d'environnement)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
python src/monitor.py [--simulate-drift]             # surveillance de la dérive
```

## Correspondance avec le socle commun
| Exigence | Où |
|---|---|
| 1. Cadrage | `docs/cadrage.md` |
| 2. Environnement reproductible | `requirements.txt`, `requirements-api.txt`, `scripts/run_all.sh` |
| 3. MLflow (≥ 15 runs, registre, alias, retour arrière) | `src/train.py`, `src/register.py`, `src/rollback.py`, `docs/captures/mlflow_*.png` |
| 4. DVC | `dvc.yaml`, `dvc.lock`, `data/raw/*.dvc`, `models/champion.dvc` |
| 5. AutoML vs référence | `src/automl.py`, `docs/automl.md` |
| 6. Explicabilité, équité, fiche modèle | `src/explain.py`, `docs/explicabilite/`, `docs/fiche_modele.md` |
| 7. Docker | `Dockerfile`, `.dockerignore`, `docs/docker.md` |
| 8. API (validation, authentification, tests, latence) | `api/main.py`, `tests/test_api.py`, `docs/latence.md` |
| 9. Interface (erreurs, hors ligne, version du modèle) | `app/streamlit_app.py`, `docs/captures/ui_*.png` |
| 10. Industrialisation (dérive, seuil, réentraînement, retour arrière) | `src/monitor.py`, `monitoring/`, `docs/runbook.md` |

## API
- `GET /health` ; `POST /predict` (en-tête `X-API-Key`, clé lue dans la variable `API_KEY`).
- Latence mesurée (300 requêtes) : p50 5.3 ms, p95 6.3 ms, p99 6.8 ms (`docs/latence.md`).
- 9 tests automatisés : `python -m pytest -q`.

## Captures

**Traçabilité : 18 runs MLflow comparés (PR-AUC, rappel, coût) et registre avec alias `champion`**

![Runs MLflow](docs/captures/mlflow_runs.png)
![Registre MLflow](docs/captures/mlflow_registry.png)

**API : documentation interactive (validation, authentification par `X-API-Key`)**

![Swagger de l'API](docs/captures/api_swagger.png)

**Interface : usage normal, mode hors ligne avec file d'attente, renvoi**

![Interface normale](docs/captures/ui_normal.png)
![Mode hors ligne](docs/captures/ui_hors_ligne.png)
![Renvoi des demandes](docs/captures/ui_renvoi.png)

**Surveillance Node-RED : cas normal et alerte de dérive**

![Node-RED OK](docs/captures/nodered_ok.png)
![Node-RED alerte](docs/captures/nodered_alerte.png)

## EDA avec Orange
Exploration visuelle des données brutes avec Orange 3 : workflow [`docs/eda_orange.ows`](docs/eda_orange.ows) (File → Select Columns → Distributions, Box Plot). Les identifiants (PatientId, AppointmentID) et AppointmentDay sont exclus des variables explicatives ; `No-show` est la cible.

![Workflow Orange](docs/captures/eda_orange_workflow.png)
![Distribution de l'âge selon No-show](docs/captures/eda_orange_age.png)
![Box plot de l'âge selon No-show](docs/captures/eda_orange_boxplot.png)

Constat : l'âge moyen est de 34,3 ans pour les absents contre 37,8 ans pour les présents (test t de Student = 20,8, p < 0,001, N = 110 527). L'écart est significatif mais modeste : l'âge seul n'explique pas l'absence, ce qui justifie l'usage d'autres variables (délai d'attente, SMS, historique).

## Responsabilité et données
Aucune donnée personnelle réelle versionnée (jeu public). Le modèle propose, une personne décide. Voir la section loi 09-08 dans `docs/fiche_modele.md`.