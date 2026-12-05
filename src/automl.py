import mlflow
import pandas as pd
from flaml import AutoML

from train import CAT, NUM, best_threshold, evaluate, temporal_split

TIME_BUDGET = 120  # secondes


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("noshow-radiologie")

    df = pd.read_parquet("data/processed/appointments.parquet")
    cats = {c: sorted(df[c].unique()) for c in CAT}
    tr, va, te = temporal_split(df)

    def X(d):
        x = d[NUM + CAT].copy()
        for c in CAT:
            x[c] = pd.Categorical(x[c], categories=cats[c])
        return x

    automl = AutoML()
    automl.fit(
        X(tr), tr["y"].values, X_val=X(va), y_val=va["y"].values,
        task="classification", metric="ap", time_budget=TIME_BUDGET,
        estimator_list=["xgboost", "rf", "extra_tree", "lrl1"],
        seed=42, verbose=1,
    )

    pv = automl.predict_proba(X(va))[:, 1]
    pt = automl.predict_proba(X(te))[:, 1]
    t = best_threshold(va["y"].values, pv)

    with mlflow.start_run(run_name="automl_flaml"):
        mlflow.log_params({"model": "flaml", "time_budget": TIME_BUDGET,
                           "metric": "ap", "best_estimator": automl.best_estimator,
                           "threshold": round(t, 3), "split": "temporel 70/15/15"})
        mlflow.log_params({f"cfg_{k}": v for k, v in automl.best_config.items()})
        metrics = {**evaluate(va["y"].values, pv, t, "val"),
                   **evaluate(te["y"].values, pt, t, "test")}
        mlflow.log_metrics(metrics)
        print("Meilleur estimateur:", automl.best_estimator, automl.best_config)
        print({k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()