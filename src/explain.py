from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap

from train import CAT, NUM, best_threshold, temporal_split

OUT = Path("docs/explicabilite")


def group_table(te, pred, col):
    rows = []
    for g, d in te.groupby(col, observed=True):
        m = d.index
        y = d["y"].values
        p = pred[te.index.get_indexer(m)]
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        rows.append({
            "groupe": col, "valeur": str(g), "n": len(d),
            "taux_no_show": round(y.mean(), 3),
            "taux_signalés": round(p.mean(), 3),
            "recall": round(tp / max(tp + fn, 1), 3),
            "précision": round(tp / max(tp + fp, 1), 3),
        })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    pipe = mlflow.sklearn.load_model("models:/noshow-model@champion")

    df = pd.read_parquet("data/processed/appointments.parquet")
    _, va, te = temporal_split(df)
    threshold = best_threshold(va["y"].values, pipe.predict_proba(va[NUM + CAT])[:, 1])
    te = te.reset_index(drop=True)
    proba = pipe.predict_proba(te[NUM + CAT])[:, 1]
    pred = (proba >= threshold).astype(int)
    print(f"Seuil retenu (validation): {threshold:.2f}")

    # --- Explication globale et locale (SHAP) ---
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    sample = te[NUM + CAT].sample(2000, random_state=42)
    Xt = pre.transform(sample)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xt)

    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(OUT / "shap_global_beeswarm.png", dpi=150)
    plt.close()

    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=names, plot_type="bar", show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(OUT / "shap_global_bar.png", dpi=150)
    plt.close()

    i = int(np.argmax(clf.predict_proba(Xt)[:, 1]))
    expl = shap.Explanation(values=sv[i], base_values=float(np.ravel(explainer.expected_value)[0]),
                            data=Xt[i], feature_names=list(names))
    plt.figure()
    shap.plots.waterfall(expl, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(OUT / "shap_local_patient_risque_max.png", dpi=150)
    plt.close()

    # --- Équité : performance par groupe ---
    te["tranche_age"] = pd.cut(te["Age"], [-1, 17, 39, 64, 200],
                               labels=["0-17", "18-39", "40-64", "65+"])
    te["délai_réservation"] = pd.cut(te["lead_days"], [-1, 2, 7, 30, 10000],
                                     labels=["0-2 j", "3-7 j", "8-30 j", ">30 j"])
    tables = pd.concat([group_table(te, pred, c)
                        for c in ["Gender", "tranche_age", "délai_réservation"]])
    tables.to_csv(OUT / "equite.csv", index=False)
    print(tables.to_string(index=False))
    for c in ["Gender", "tranche_age", "délai_réservation"]:
        r = tables[tables["groupe"] == c]["recall"]
        print(f"Écart de recall max entre groupes ({c}): {r.max() - r.min():.3f}")


if __name__ == "__main__":
    main()