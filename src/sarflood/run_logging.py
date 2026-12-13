"""MLflow logging shared by every model run (Baseline, U-Net Challenger)."""

import json

import mlflow
from databricks.sdk import WorkspaceClient

from sarflood.data.dataset_folder import DatasetManifest
from sarflood.evaluate import ChipScore, split_metrics

EXPERIMENT_NAME = "sarflood"
MANIFEST_COLUMNS = ("patch_id", "chip_id", "split", "row_off", "col_off")


def log_dataset(manifest: DatasetManifest) -> None:
    """The Dataset version ID as tag and param (the gate reads the tag), its config and its
    Patch manifest."""
    mlflow.set_tag("dataset_version", manifest.dataset_version)
    mlflow.log_params({"dataset_version": manifest.dataset_version, "dataset_name": manifest.name})
    mlflow.log_dict(json.loads(manifest.config_json), "dataset/config.json")
    patches = [
        {column: getattr(p, column) for column in MANIFEST_COLUMNS} for p in manifest.patches
    ]
    mlflow.log_dict(
        {"dataset_version": manifest.dataset_version, "patches": patches}, "dataset/manifest.json"
    )


def log_scores(scores: list[ChipScore]) -> None:
    """Per-split metrics as `<split>_<metric>` and every per-Chip score as a table."""
    for split, metrics in split_metrics(scores).items():
        mlflow.log_metrics({f"{split}_{name}": float(value) for name, value in metrics.items()})
    chip_rows = [score.row() for score in scores]
    columns = {column: [row[column] for row in chip_rows] for column in chip_rows[0]}
    mlflow.log_table(columns, "chip_scores.json")


def use_databricks_experiment() -> str:
    """Log to Databricks MLflow and UC, in the shared experiment of the authenticated user
    (the same one the bundle jobs use when they run as that user). Returns its ID."""
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    user = WorkspaceClient().current_user.me().user_name
    return mlflow.set_experiment(f"/Users/{user}/{EXPERIMENT_NAME}").experiment_id
