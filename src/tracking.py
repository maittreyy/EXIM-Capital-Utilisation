"""MLflow model versioning and run tracking.

On Databricks, MLflow is built in and this logs params, metrics, the fitted
model, and the scaler, then registers a new model version. Locally, if MLflow
isn't installed the functions degrade gracefully so the rest of the pipeline
still runs and reproduces.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import config

try:  # MLflow is native on Databricks; optional locally.
    import mlflow
    import mlflow.sklearn

    _HAS_MLFLOW = True
except Exception:  # pragma: no cover - exercised only without mlflow
    _HAS_MLFLOW = False


def available() -> bool:
    return _HAS_MLFLOW


def log_run(result, output_dir: Path, register: bool = True) -> str | None:
    """Log a GMM result to MLflow. Returns the run_id, or None if unavailable.

    Logs the component-selection params, fit/segmentation metrics, the headline
    undisbursed-capital figure, and the model + scaler as artifacts.
    """
    if not _HAS_MLFLOW:
        print("[mlflow] not installed - skipping tracking (pipeline still ran).")
        return None

    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "n_components": result.n_components,
                "covariance_type": config.GMM_COVARIANCE_TYPE,
                "features": ",".join(result.features),
                "low_utilization_threshold": config.LOW_UTILIZATION_THRESHOLD,
                "risk_score_flag_threshold": config.RISK_SCORE_FLAG_THRESHOLD,
            }
        )
        mlflow.log_metrics(
            {
                "bic": result.bic,
                "aic": result.aic,
                "silhouette": result.silhouette,
                "n_flagged": result.n_flagged,
                "total_undisbursed_flagged": result.total_undisbursed_flagged,
                "n_low_util_clusters": len(result.low_util_clusters),
            }
        )
        mlflow.set_tags({"project": "exim_capital_utilization", "stage": "segmentation"})

        # Persist the cluster summary as a JSON artifact for the run.
        summary_path = Path(output_dir) / "cluster_summary.json"
        summary_path.write_text(
            json.dumps(result.cluster_summary.to_dict(orient="records"), indent=2)
        )
        mlflow.log_artifact(str(summary_path))

        mlflow.sklearn.log_model(result.scaler, artifact_path="scaler")
        kwargs = {}
        if register:
            kwargs["registered_model_name"] = config.MLFLOW_REGISTERED_MODEL
        mlflow.sklearn.log_model(result.model, artifact_path="gmm", **kwargs)

        print(f"[mlflow] logged run {run.info.run_id}")
        return run.info.run_id
