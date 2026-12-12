"""Bundle job: register a deliberately weak model as `@challenger`, to check the gate refuses it.

    register_dummy_challenger.py CATALOG SCHEMA MODEL_NAME

An Otsu-style VH threshold set far too low (Chip-path VH 0.05 = -28.75 dB), so it marks
almost nothing as water. It keeps the Champion's Chip path and Dataset version, so the gate
scores it on the same Chips. The run is tagged `dummy=true`; this model must never be
promoted.
"""

import argparse

import mlflow
import numpy as np
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from sarflood.models.baseline import OtsuBaseline
from sarflood.models.pyfunc import WaterMaskModel, pyfunc_spec
from sarflood.registry import CHALLENGER, champion_lineage
from sarflood.storage import UcSchema

EXPERIMENT_NAME = "sarflood"
WEAK_VH_THRESHOLD = 0.05
SIGNATURE_SAMPLE = np.full((1, 2, 64, 64), -15.0, dtype=np.float32)


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    user = spark.sql("SELECT current_user()").first()[0]
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(f"/Users/{user}/{EXPERIMENT_NAME}")
    model_name = UcSchema(catalog=args.catalog, name=args.schema).table_full_name(args.model_name)

    champion = champion_lineage(model_name)
    champion_model = mlflow.pyfunc.load_model(f"models:/{model_name}/{champion.model_version}")
    chip_path = champion_model.unwrap_python_model().chip_path
    weak = WaterMaskModel(OtsuBaseline(vh_threshold=WEAK_VH_THRESHOLD), chip_path)

    with mlflow.start_run(run_name="dummy-weak-challenger"):
        mlflow.set_tags({"dataset_version": champion.dataset_version, "dummy": "true"})
        mlflow.log_params({"model_type": "otsu_vh_dummy", "vh_threshold": WEAK_VH_THRESHOLD})
        info = mlflow.pyfunc.log_model(
            name="model", registered_model_name=model_name, **pyfunc_spec(weak, SIGNATURE_SAMPLE)
        )
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(model_name, CHALLENGER, version)
    print(f"{model_name} v{version} (dummy, VH < {WEAK_VH_THRESHOLD}) set as @{CHALLENGER}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    return parser.parse_args()


if __name__ == "__main__":
    main()
