import json
from pathlib import Path

import cloudpickle
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from train import CAT, NUM, best_threshold, temporal_split

OUT = Path("models/champion")


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mv = MlflowClient().get_model_version_by_alias("noshow-model", "champion")
    pipe = mlflow.sklearn.load_model("models:/noshow-model@champion")

    df = pd.read_parquet("data/processed/appointments.parquet")
    _, va, _ = temporal_split(df)
    thr = best_threshold(va["y"].values, pipe.predict_proba(va[NUM + CAT])[:, 1])

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "model.pkl", "wb") as f:
        cloudpickle.dump(pipe, f)
    meta = {"name": "noshow-model", "version": str(mv.version), "alias": "champion",
            "threshold": round(thr, 3)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Modèle exporté :", meta)


if __name__ == "__main__":
    main()