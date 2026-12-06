import os

os.environ["API_KEY"] = "test-key"

import pytest
from fastapi.testclient import TestClient

from api.main import app

KEY = {"X-API-Key": "test-key"}
OK = {"Age": 34, "Gender": "F", "Neighbourhood": "JARDIM DA PENHA", "Scholarship": 0,
      "Hypertension": 0, "Diabetes": 0, "Alcoholism": 0, "Handicap": 0,
      "SMS_received": 1, "lead_days": 10, "weekday": 2}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(client):
    r = client.post("/predict", json=OK, headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["risque"] <= 1
    assert isinstance(body["relancer"], bool)
    assert "X-Process-Time-ms" in r.headers


def test_sans_cle(client):
    assert client.post("/predict", json=OK).status_code == 401


def test_mauvaise_cle(client):
    assert client.post("/predict", json=OK, headers={"X-API-Key": "x"}).status_code == 401


def test_age_invalide(client):
    assert client.post("/predict", json={**OK, "Age": 200}, headers=KEY).status_code == 422


def test_genre_invalide(client):
    assert client.post("/predict", json={**OK, "Gender": "X"}, headers=KEY).status_code == 422


def test_champ_manquant(client):
    bad = {k: v for k, v in OK.items() if k != "lead_days"}
    assert client.post("/predict", json=bad, headers=KEY).status_code == 422


def test_quartier_inconnu(client):
    r = client.post("/predict", json={**OK, "Neighbourhood": "QUARTIER INEXISTANT"}, headers=KEY)
    assert r.status_code == 200


def test_meme_jour_moins_risque(client):
    r0 = client.post("/predict", json={**OK, "lead_days": 0}, headers=KEY).json()["risque"]
    r20 = client.post("/predict", json={**OK, "lead_days": 20}, headers=KEY).json()["risque"]
    assert r0 < r20