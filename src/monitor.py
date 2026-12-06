import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["Age", "lead_days", "Scholarship", "Hypertension", "Diabetes",
            "Alcoholism", "Handicap", "SMS_received", "Gender",
            "Neighbourhood", "weekday"]
NUM = ["Age", "lead_days"]
CAT = ["Gender", "Neighbourhood", "SMS_received"]
PSI_WARN, PSI_ALERT = 0.1, 0.2
EPS = 1e-4


def psi_props(p, q):
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_num(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    return psi_props(p, q)


def psi_cat(ref, cur):
    ref, cur = ref.astype(str), cur.astype(str)
    cats = sorted(set(ref) | set(cur))
    p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values
    q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    return psi_props(p, q)


def statut(v):
    return "ALERTE" if v >= PSI_ALERT else "surveillance" if v >= PSI_WARN else "ok"


def main():
    simulate = "--simulate-drift" in sys.argv
    df = pd.read_parquet("data/processed/appointments.parquet")
    n = len(df)
    ref = df.iloc[: int(n * 0.70)]       # données d'entraînement
    cur = df.iloc[int(n * 0.85):].copy()  # fenêtre récente (test)
    if simulate:  # simulation: patients plus âgés, rendez-vous pris bien plus tôt
        cur["lead_days"] = (cur["lead_days"] * 2.5).round().astype(int)
        cur["Age"] = (cur["Age"] + 20).clip(upper=110)

    with open("models/champion/model.pkl", "rb") as f:
        model = pickle.load(f)
    meta = json.load(open("models/champion/meta.json"))
    s_ref = model.predict_proba(ref[FEATURES])[:, 1]
    s_cur = model.predict_proba(cur[FEATURES])[:, 1]

    psi = {c: psi_num(ref[c], cur[c]) for c in NUM}
    psi.update({c: psi_cat(ref[c], cur[c]) for c in CAT})
    psi["score_modele"] = psi_num(pd.Series(s_ref), pd.Series(s_cur))

    pire = max(psi.values())
    rapport = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "modele": f"{meta['name']} v{meta['version']} ({meta['alias']})",
        "simulation_drift": simulate,
        "n_reference": len(ref), "n_courant": len(cur),
        "seuils": {"surveillance": PSI_WARN, "alerte": PSI_ALERT},
        "psi": {k: round(v, 4) for k, v in psi.items()},
        "statuts": {k: statut(v) for k, v in psi.items()},
        "psi_max": round(pire, 4),
        "alerte": bool(pire >= PSI_ALERT),
        "action": ("Réentraîner puis valider le candidat (voir docs/runbook.md)"
                   if pire >= PSI_ALERT else "Aucune action"),
    }
    Path("monitoring").mkdir(exist_ok=True)
    Path("monitoring/report.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False))

    print(f"Modèle {rapport['modele']} | simulation={simulate}")
    for k, v in psi.items():
        print(f"  {k:14s} PSI={v:.4f}  {statut(v)}")
    print("=> ALERTE" if rapport["alerte"] else "=> OK")
    sys.exit(2 if rapport["alerte"] else 0)


if __name__ == "__main__":
    main()