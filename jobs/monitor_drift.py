"""Bundle job task: measure input and prediction drift for predicted Scenes and Drift windows.

    monitor_drift.py CATALOG SCHEMA MONITORING_CONFIG

Runs after batch inference. For each `scene_predictions` row with no `scene_drift` row yet:
read the Scene again, put it through the Chip path of the model version that predicted it,
compute its histogram and PSI per channel against that version's Drift reference, check the
water fraction against the bounds, and append one `scene_drift` row with the Scene's lineage.
Scenes predicted before this task existed are measured on its first run.

Then, for each model version that got new Scenes in this run and has at least N measured
Scenes, append one `drift_windows` row: the pooled PSI of its last N Scenes (ADR 0002).
"""

import argparse
from dataclasses import asdict
from functools import cache
from pathlib import Path

import mlflow
from pyspark.sql import SparkSession

from sarflood.infer import SCENE_PREDICTIONS, ScenePredictionRecord
from sarflood.monitor import (
    DRIFT_WINDOWS,
    SCENE_DRIFT,
    DriftWindowRecord,
    MonitoringConfig,
    SceneDriftRecord,
    SceneInputDrift,
    drift_record,
    drift_window_record,
    input_drift,
    load_monitoring_config,
    scene_histogram,
)
from sarflood.registry import drift_inputs
from sarflood.scene import read_scene
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema

HISTOGRAM_STRIP_ROWS = 1024  # bounds memory on large Raw path Scenes
ModelVersion = tuple[str, str]  # (full UC model name, version)


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    tables = DriftTables(spark, UcSchema(catalog=args.catalog, name=args.schema))
    tables.create_if_missing()
    mlflow.set_registry_uri("databricks-uc")

    config = load_monitoring_config(args.monitoring_config)
    for model_version in measure_new_scenes(tables, config):
        measure_drift_window(tables, model_version, config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("monitoring_config", type=Path)
    return parser.parse_args()


def measure_new_scenes(tables: "DriftTables", config: MonitoringConfig) -> set[ModelVersion]:
    """Append a `scene_drift` row per unmeasured Scene; return the model versions touched."""
    pending = tables.unmeasured_predictions()
    print(f"{len(pending)} Scene prediction(s) without drift measurement")
    for prediction in pending:
        record = measure_scene(prediction, config)
        tables.append_scene(record)
        print(
            f"{record.scene_id} v{record.model_version}: PSI vv {record.psi_vv}, "
            f"vh {record.psi_vh}, water fraction {record.water_fraction}, "
            f"prediction warn {record.prediction_drift_warn}"
        )
    return {(prediction.model_name, prediction.model_version) for prediction in pending}


def measure_scene(prediction: ScenePredictionRecord, config: MonitoringConfig) -> SceneDriftRecord:
    reference, chip_path = model_drift_inputs(prediction.model_name, prediction.model_version)
    scene = read_scene(Path(prediction.scene_path))
    strips = (strip.db for strip in scene.strips(rows=HISTOGRAM_STRIP_ROWS))
    histogram = scene_histogram(strips, chip_path, reference)
    return drift_record(
        prediction, SceneInputDrift(histogram, input_drift(reference, histogram)), config
    )


def measure_drift_window(
    tables: "DriftTables", model_version: ModelVersion, config: MonitoringConfig
) -> None:
    window = tables.latest_scenes(model_version, config.drift_window_size)
    name, version = model_version
    if len(window) < config.drift_window_size:
        print(f"v{version}: {len(window)} of {config.drift_window_size} Scenes, no Drift window")
        return
    reference, _ = model_drift_inputs(name, version)
    record = drift_window_record(reference, window, config)
    tables.append_window(record)
    print(
        f"v{version} Drift window {record.scene_ids}: pooled PSI vv {record.psi_vv:.3f}, "
        f"vh {record.psi_vh:.3f}, threshold {record.psi_warn_threshold}, "
        f"input warn {record.input_drift_warn}"
    )


model_drift_inputs = cache(drift_inputs)  # one load per model version, not per Scene


class DriftTables:
    """Reads `scene_predictions`; appends to the append-only `scene_drift` and
    `drift_windows` Delta tables."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._predictions = uc_schema.table_full_name(SCENE_PREDICTIONS.name)
        self._scene_drift = uc_schema.table_full_name(SCENE_DRIFT.name)
        self._windows = uc_schema.table_full_name(DRIFT_WINDOWS.name)

    def create_if_missing(self) -> None:
        for table, full_name in ((SCENE_DRIFT, self._scene_drift), (DRIFT_WINDOWS, self._windows)):
            for statement in table.statements(full_name):
                self._spark.sql(statement)

    def unmeasured_predictions(self) -> list[ScenePredictionRecord]:
        query = (
            f"SELECT p.* FROM {self._predictions} p LEFT ANTI JOIN {self._scene_drift} d "
            "USING (scene_id, model_name, model_version) ORDER BY p.predicted_at"
        )
        return [ScenePredictionRecord(**row.asDict()) for row in self._spark.sql(query).collect()]

    def latest_scenes(self, model_version: ModelVersion, count: int) -> list[SceneDriftRecord]:
        """The last `count` Scenes with valid pixels predicted by one model version."""
        query = (
            f"SELECT * FROM {self._scene_drift} "
            "WHERE model_name = :model_name AND model_version = :model_version "
            f"AND psi_vv IS NOT NULL ORDER BY predicted_at DESC LIMIT {int(count)}"
        )
        name, version = model_version
        params = {"model_name": name, "model_version": version}
        rows = self._spark.sql(query, args=params).collect()
        return [SceneDriftRecord(**row.asDict()) for row in rows]

    def append_scene(self, record: SceneDriftRecord) -> None:
        self._append(record, SceneDriftRecord, self._scene_drift)

    def append_window(self, record: DriftWindowRecord) -> None:
        self._append(record, DriftWindowRecord, self._windows)

    def _append(self, record, row_type: type, full_name: str) -> None:
        frame = self._spark.createDataFrame([asdict(record)], ddl_for(row_type))
        frame.write.mode("append").saveAsTable(full_name)


if __name__ == "__main__":
    main()
