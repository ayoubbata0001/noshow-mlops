import sys

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()
NAME = "noshow-model"


def show():
    champ = client.get_model_version_by_alias(NAME, "champion").version
    versions = client.search_model_versions(f"name='{NAME}'")
    for mv in sorted(versions, key=lambda m: int(m.version)):
        pr = client.get_run(mv.run_id).data.metrics.get("val_pr_auc")
        mark = "  <- champion" if mv.version == champ else ""
        print(f"v{mv.version}  run={mv.run_id[:8]}  val_pr_auc={pr}{mark}")


if __name__ == "__main__":
    show()
    if len(sys.argv) > 1:
        client.set_registered_model_alias(NAME, "champion", sys.argv[1])
        print(f"\nRollback: champion -> v{sys.argv[1]}\n")
        show()