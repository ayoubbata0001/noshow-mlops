import json
import os
import pickle
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/champion"))
FEATURES = ["Age", "lead_days", "Scholarship", "Hypertension", "Diabetes",
            "Alcoholism", "Handicap", "SMS_received", "Gender", "Neighbourhood", "weekday"]


class Patient(BaseModel):
    Age: int = Field(ge=0, le=110)
    Gender: Literal["F", "M"]
    Neighbourhood: str = Field(min_length=1, max_length=80)
    Scholarship: Literal[0, 1]
    Hypertension: Literal[0, 1]
    Diabetes: Literal[0, 1]
    Alcoholism: Literal[0, 1]
    Handicap: int = Field(ge=0, le=4)
    SMS_received: Literal[0, 1]
    lead_days: int = Field(ge=0, le=365, description="Jours entre la prise et le rendez-vous")
    weekday: int = Field(ge=0, le=6, description="0 = lundi")


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_DIR / "model.pkl", "rb") as f:
        app.state.model = pickle.load(f)
    app.state.meta = json.loads((MODEL_DIR / "meta.json").read_text())
    yield


app = FastAPI(title="API no-show imagerie", version="1.0", lifespan=lifespan)


def verify_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("API_KEY", "")
    if not expected or not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Clé API invalide ou absente")


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


@app.get("/health")
def health(request: Request):
    return {"status": "ok", **request.app.state.meta}


@app.post("/predict")
def predict(p: Patient, request: Request, _: None = Depends(verify_key)):
    row = p.model_dump()
    row["weekday"] = str(row["weekday"])
    X = pd.DataFrame([row])[FEATURES]
    risk = float(request.app.state.model.predict_proba(X)[0, 1])
    meta = request.app.state.meta
    return {
        "risque": round(risk, 3),
        "relancer": risk >= meta["threshold"],
        "seuil": meta["threshold"],
        "modele": f'{meta["name"]} v{meta["version"]} ({meta["alias"]})',
        "avertissement": "Aide à la décision : une personne décide.",
    }