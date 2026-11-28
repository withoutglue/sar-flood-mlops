"""Roihu check: outbound internet from this node, then MLflow log + load @champion."""

import os
import socket
import urllib.request

import mlflow
import numpy as np
from databricks.sdk import WorkspaceClient

EXPERIMENT_NAME = "sarflood-day1"
MODEL_NAME = "workspace.sarflood_dev.day1_dummy"
CHAMPION_ALIAS = "champion"
PATCH_SIZE = 256

PROBE_TARGETS = {
    "pypi": "https://pypi.org/simple/",
    "planetary_computer_stac": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "gcs_sen1floods11": "https://storage.googleapis.com/sen1floods11/v1.1/catalog/sen1floods11_hand_labeled_label/collection.json",
    "cdse_stac": "https://catalogue.dataspace.copernicus.eu/stac",
    "databricks_host": os.environ.get("DATABRICKS_HOST", "https://invalid.example"),
}


def main() -> None:
    print(f"node={socket.gethostname()} slurm_job={slurm_job_id()}")
    report_outbound_access()
    log_run_from_this_node()
    predict_with_champion()


def slurm_job_id() -> str:
    return os.environ.get("SLURM_JOB_ID", "none (login node)")


def report_outbound_access() -> None:
    for name, url in PROBE_TARGETS.items():
        print(f"  {name:26s} {probe(url)}")


def probe(url: str, timeout_s: float = 10.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            return f"OK {response.status}"
    except urllib.error.HTTPError as error:
        return f"OK-HTTP {error.code}"
    except (urllib.error.URLError, OSError) as error:
        return f"BLOCKED {type(error).__name__}: {str(error)[:80]}"


def log_run_from_this_node() -> None:
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(experiment_path_for_current_user())
    with mlflow.start_run(run_name=f"roihu-check-{slurm_job_id()}") as run:
        mlflow.set_tags({"compute": "roihu", "node": socket.gethostname()})
        mlflow.log_metric("probe", 1.0)
    print(f"mlflow run_id={run.info.run_id}")


def experiment_path_for_current_user() -> str:
    return f"/Users/{WorkspaceClient().current_user.me().user_name}/{EXPERIMENT_NAME}"


def predict_with_champion() -> None:
    champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    patches = np.full((1, 2, PATCH_SIZE, PATCH_SIZE), -25.0, dtype=np.float32)
    water_fraction = float(champion.predict(patches).mean())
    print(f"@{CHAMPION_ALIAS} predict OK, water_fraction={water_fraction} (expected 1.0)")


if __name__ == "__main__":
    main()
