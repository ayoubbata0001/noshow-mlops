from pathlib import Path
import itertools

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA = Path("data/raw/KaggleV2-May-2016.csv")
C_FN, C_FP = 1.0, 0.1  # coût d'un créneau perdu / d'une relance inutile (cf. docs/cadrage.md)
NUM = ["Age", "lead_days", "Scholarship", "Hypertension", "Diabetes",
       "Alcoholism", "Handicap", "SMS_received"]
CAT = ["Gender", "Neighbourhood", "weekday"]


def load_data():
    df = pd.read_csv(DATA, parse_dates=["ScheduledDay", "AppointmentDay"])
    df = df.rename(columns={"No-show": "no_show", "Hipertension": "Hypertension",
                            "Handcap": "Handicap"})
    sched = df["ScheduledDay"].dt.tz_localize(None).dt.normalize()
    appt = df["AppointmentDay"].dt.tz_localize(None).dt.normalize()
    df["lead_days"] = (appt - sched).dt.days
    df["weekday"] = appt.dt.dayofweek.astype(str)
    df["appt_date"] = appt
    df = df[(df["Age"] >= 0) & (df["Age"] <= 110) & (df["lead_days"] >= 0)].copy()
    df["y"] = (df["no_show"] == "Yes").astype(int)
    return df.sort_values("appt_date").reset_index(drop=True)


def temporal_split(df):
    n = len(df)
    i, j = int(n * 0.70), int(n * 0.85)
    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]


def make_pipe(model, scale=False):
    pre = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("pre", pre), ("clf", model)])


def best_threshold(y, p):
    ths = np.linspace(0.02, 0.98, 97)
    costs = [C_FN * ((p < t) & (y == 1)).sum() + C_FP * ((p >= t) & (y == 0)).sum()
             for t in ths]
    return float(ths[int(np.argmin(costs))])


def evaluate(y, p, t, prefix):
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    return {
        f"{prefix}_pr_auc": float(average_precision_score(y, p)),
        f"{prefix}_roc_auc": float(roc_auc_score(y, p)),
        f"{prefix}_recall": tp / max(tp + fn, 1),
        f"{prefix}_precision": tp / max(tp + fp, 1),
        f"{prefix}_cost": C_FN * fn + C_FP * fp,
    }


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("noshow-radiologie")

    tr, va, te = temporal_split(pd.read_parquet("data/processed/appointments.parquet"))
    X = lambda d: d[NUM + CAT]
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values

    def run(name, model, params, scale=False):
        pipe = make_pipe(model, scale)
        with mlflow.start_run(run_name=name):
            mlflow.log_params(params)
            mlflow.log_param("split", "temporel 70/15/15")
            pipe.fit(X(tr), ytr)
            pv = pipe.predict_proba(X(va))[:, 1]
            pt = pipe.predict_proba(X(te))[:, 1]
            t = best_threshold(yva, pv)
            mlflow.log_param("threshold", round(t, 3))
            metrics = {**evaluate(yva, pv, t, "val"), **evaluate(yte, pt, t, "test")}
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
            print(f"{name:35s} val PR-AUC={metrics['val_pr_auc']:.3f} "
                  f"test PR-AUC={metrics['test_pr_auc']:.3f}")

    run("baseline_prior", DummyClassifier(strategy="prior"), {"model": "dummy"})

    for c in [0.01, 0.1, 1.0, 10.0]:
        run(f"logreg_C{c}", LogisticRegression(C=c, max_iter=1000),
            {"model": "logreg", "C": c}, scale=True)

    for n, d, lr in itertools.product([100, 300], [3, 5, 7], [0.05, 0.1]):
        run(f"xgb_n{n}_d{d}_lr{lr}",
            XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr,
                          eval_metric="logloss", n_jobs=4, random_state=42),
            {"model": "xgboost", "n_estimators": n, "max_depth": d, "learning_rate": lr})


if __name__ == "__main__":
    main()