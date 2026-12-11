"""Bundle job task: measure input and prediction drift for every predicted Scene.

    monitor_drift.py CATALOG SCHEMA MONITORING_CONFIG

Runs after batch inference. For each `scene_predictions` row with no `scene_drift` row yet:
read the Scene again, put it through the Chip path of the model version that predicted it,
compute PSI per channel against that version's Drift reference, check the water fraction
against the bounds, and append one `scene_drift` row with the Scene's lineage. Scenes
predicted before this task existed are measured on its first run.
"""

import argparse
from dataclasses import asdict
from functools import cache
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from sarflood.drift_reference import ARTIFACT_NAME as DRIFT_REFERENCE_ARTIFACT
from sarflood.drift_reference import BackscatterHistogram
from sarflood.infer import SCENE_PREDICTIONS, ScenePredictionRecord
from sarflood.monitor import (
    SCENE_DRIFT,
    MonitoringConfig,
    SceneDriftRecord,
    drift_record,
    input_drift,
    load_monitoring_config,
    scene_histogram,
)
from sarflood.preprocess.chips import ChipPathConfig
from sarflood.scene import read_scene
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    tables = DriftTables(spark, uc_schema)
    tables.create_if_missing()
    mlflow.set_registry_uri("databricks-uc")

    config = load_monitoring_config(args.monitoring_config)
    pending = tables.unmeasured_predictions()
    print(f"{len(pending)} Scene prediction(s) without drift measurement")
    for prediction in pending:
        record = measure(prediction, config)
        tables.append(record)
        print(
            f"{record.scene_id} v{record.model_version}: PSI vv {record.psi_vv}, "
            f"vh {record.psi_vh}, water fraction {record.water_fraction}, "
            f"input warn {record.input_drift_warn}, prediction warn {record.prediction_drift_warn}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("monitoring_config", type=Path)
    return parser.parse_args()


def measure(prediction: ScenePredictionRecord, config: MonitoringConfig) -> SceneDriftRecord:
    reference, chip_path = model_drift_inputs(prediction.model_name, prediction.model_version)
    scene = read_scene(Path(prediction.scene_path))
    histogram = scene_histogram(scene.db, chip_path, reference)
    return drift_record(prediction, input_drift(reference, histogram), config)


@cache
def model_drift_inputs(
    model_name: str, version: str
) -> tuple[BackscatterHistogram, ChipPathConfig]:
    """The Drift reference and the Chip path of one registered model version."""
    run_id = MlflowClient().get_model_version(model_name, version).run_id
    reference = mlflow.artifacts.load_dict(f"runs:/{run_id}/{DRIFT_REFERENCE_ARTIFACT}")
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
    return BackscatterHistogram.from_dict(reference), model.unwrap_python_model().chip_path


class DriftTables:
    """Reads `scene_predictions`, appends to the append-only `scene_drift` Delta table."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._predictions = uc_schema.table_full_name(SCENE_PREDICTIONS.name)
        self._drift = uc_schema.table_full_name(SCENE_DRIFT.name)

    def create_if_missing(self) -> None:
        for statement in SCENE_DRIFT.statements(self._drift):
            self._spark.sql(statement)

    def unmeasured_predictions(self) -> list[ScenePredictionRecord]:
        query = (
            f"SELECT p.* FROM {self._predictions} p LEFT ANTI JOIN {self._drift} d "
            "USING (scene_id, model_name, model_version) ORDER BY p.predicted_at"
        )
        return [ScenePredictionRecord(**row.asDict()) for row in self._spark.sql(query).collect()]

    def append(self, record: SceneDriftRecord) -> None:
        frame = self._spark.createDataFrame([asdict(record)], ddl_for(SceneDriftRecord))
        frame.write.mode("append").saveAsTable(self._drift)


if __name__ == "__main__":
    main()
