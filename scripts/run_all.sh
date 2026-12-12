#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

test -f data/raw/KaggleV2-May-2016.csv || {
  echo "Télécharger KaggleV2-May-2016.csv dans data/raw/ (voir README)"; exit 1; }

dvc repro --force
python src/automl.py
python src/register.py
python src/explain.py
python src/export_model.py
python -m pytest -q
python src/monitor.py || test $? -eq 2
docker build -t noshow-api:1.0 .
echo "Chaîne complète OK"