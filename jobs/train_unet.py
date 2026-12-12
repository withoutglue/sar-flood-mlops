"""Train a U-Net Challenger on a Dataset version and register it as `@challenger`.

    train_unet.py CATALOG SCHEMA MODEL_NAME DATASET_VERSION_NAME CONFIG [--patches-root DIR]

Runs the same on Databricks, the laptop and Roihu: no Spark. It reads the Dataset version
folder (`manifests/<name>.json` and the Patch files) under the patches root, by default the
patches Volume. Off Databricks, copy the folder first and pass --patches-root; MLflow logs to
the Databricks workspace of the default auth profile (or DATABRICKS_CONFIG_PROFILE /
DATABRICKS_HOST + DATABRICKS_TOKEN), to the same experiment as the bundle jobs. The model is
registered as CATALOG.SCHEMA.MODEL_NAME. Run the Evaluation gate next.
"""

import argparse
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient

from sarflood.challenger import train_challenger
from sarflood.data.dataset_folder import DatasetFolder
from sarflood.storage import UcSchema, Volume
from sarflood.train import load_train_config

EXPERIMENT_NAME = "sarflood"


def main() -> None:
    args = parse_args()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    patches_root = args.patches_root or uc_schema.volume_path(Volume.PATCHES)
    folder = DatasetFolder.open(patches_root, args.dataset_version_name)
    config = load_train_config(args.config)
    print(
        f"Dataset version {folder.manifest.name} ({folder.manifest.dataset_version}) at "
        f"{patches_root}: {len(folder.manifest.patches)} Patches"
    )
    use_databricks_mlflow()
    train_challenger(folder, config, uc_schema.table_full_name(args.model_name))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("dataset_version_name", help="e.g. v1")
    parser.add_argument("config", type=Path)
    parser.add_argument("--patches-root", type=Path, help="default: the patches Volume")
    return parser.parse_args()


def use_databricks_mlflow() -> None:
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    user = WorkspaceClient().current_user.me().user_name
    mlflow.set_experiment(f"/Users/{user}/{EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()
