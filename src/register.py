import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()
exp = client.get_experiment_by_name("noshow-radiologie")

best = client.search_runs(
    [exp.experiment_id],
    filter_string="params.model != 'flaml'",
    order_by=["metrics.val_pr_auc DESC"],
    max_results=1,
)[0]
print("Meilleur run (validation):", best.info.run_name, best.data.metrics["val_pr_auc"])

mv = mlflow.register_model(f"runs:/{best.info.run_id}/model", "noshow-model")
client.set_registered_model_alias("noshow-model", "champion", mv.version)
print("noshow-model v", mv.version, "-> alias champion")