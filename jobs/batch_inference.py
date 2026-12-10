"""Bundle job: predict every new Scene in `landing/` with the Champion.

    batch_inference.py CATALOG SCHEMA MODEL_NAME

For each GeoTIFF in the `landing` Volume that the current Champion has not processed: check
the inference input contract, cut it into Tiles, predict, write the stitched Water mask to the
`predictions` Volume and append one `scene_predictions` row with lineage. A row is appended
after each Scene, so a run that stops halfway keeps what it finished.

A file that breaks the contract is not predicted. The other Scenes still run, then the job
fails and names the rejected files, so a bad upload is seen and not skipped silently.
"""

import argparse
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from sarflood.infer import (
    SCENE_PREDICTIONS,
    ChampionLineage,
    ScenePredictionRecord,
    predict_scene,
    prediction_record,
    scenes_to_predict,
    water_mask_path,
    write_water_mask,
)
from sarflood.scene import SceneContractError, read_scene
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema, Volume

CHAMPION = "champion"


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    table = PredictionsTable(spark, uc_schema.table_full_name(SCENE_PREDICTIONS.name))
    table.create_if_missing()

    mlflow.set_registry_uri("databricks-uc")
    lineage = champion_lineage(uc_schema.table_full_name(args.model_name))
    landing = uc_schema.volume_path(Volume.LANDING).iterdir()
    pending = scenes_to_predict(landing, table.processed_scene_ids(lineage))
    print(f"@{CHAMPION} = v{lineage.model_version}: {len(pending)} new Scene(s) in landing/")
    if pending:
        predictor = ScenePredictor(lineage, uc_schema.volume_path(Volume.PREDICTIONS))
        predict_pending(pending, predictor, table)


def predict_pending(
    pending: list[Path], predictor: "ScenePredictor", table: "PredictionsTable"
) -> None:
    """Predict and record each Scene; fail after the last one if any file was rejected."""
    rejected = []
    for scene_path in pending:
        try:
            record = predictor.predict(scene_path)
        except SceneContractError as error:
            print(f"REJECTED {error}")
            rejected.append(scene_path.name)
            continue
        table.append(record)
        print(
            f"{record.scene_id}: water fraction {record.water_fraction}, "
            f"valid {record.valid_fraction:.3f} -> {record.water_mask_path}"
        )
    if rejected:
        raise RuntimeError(f"{len(rejected)} file(s) in landing/ are not Scenes: {rejected}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    return parser.parse_args()


def champion_lineage(model_name: str) -> ChampionLineage:
    """The version @champion points to now, and the Dataset version its run was trained on."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, CHAMPION)
    tags = client.get_run(version.run_id).data.tags
    if "dataset_version" not in tags:
        raise RuntimeError(f"{model_name} v{version.version}: run has no dataset_version tag")
    return ChampionLineage(model_name, str(version.version), tags["dataset_version"])


class PredictionsTable:
    """The append-only `scene_predictions` Delta table."""

    def __init__(self, spark: SparkSession, full_name: str) -> None:
        self._spark = spark
        self._full_name = full_name

    def create_if_missing(self) -> None:
        for statement in SCENE_PREDICTIONS.statements(self._full_name):
            self._spark.sql(statement)

    def processed_scene_ids(self, lineage: ChampionLineage) -> set[str]:
        query = (
            f"SELECT DISTINCT scene_id FROM {self._full_name} "
            "WHERE model_name = :model_name AND model_version = :model_version"
        )
        params = {"model_name": lineage.model_name, "model_version": lineage.model_version}
        return {row.scene_id for row in self._spark.sql(query, args=params).collect()}

    def append(self, record: ScenePredictionRecord) -> None:
        frame = self._spark.createDataFrame([asdict(record)], ddl_for(ScenePredictionRecord))
        frame.write.mode("append").saveAsTable(self._full_name)


class ScenePredictor:
    """Predicts one Scene with a fixed model version and writes its Water mask."""

    def __init__(self, lineage: ChampionLineage, predictions_root: Path) -> None:
        self._lineage = lineage
        self._predictions_root = predictions_root
        # Load by version, not alias, so a promotion during the run cannot mix two models.
        uri = f"models:/{lineage.model_name}/{lineage.model_version}"
        self._model = mlflow.pyfunc.load_model(uri)

    def predict(self, scene_path: Path) -> ScenePredictionRecord:
        scene = read_scene(scene_path)
        mask = predict_scene(self._model.predict, scene)
        mask_path = water_mask_path(self._predictions_root, self._lineage, scene.scene_id)
        _write_via_local_disk(mask_path, lambda local: write_water_mask(local, mask, scene))
        return prediction_record(scene, mask, self._lineage, mask_path)


def _write_via_local_disk(target: Path, write: Callable[[Path], Path]) -> None:
    """GeoTIFF writes seek back into the file, which Volume FUSE paths may not support."""
    with tempfile.TemporaryDirectory() as tmp:
        local = write(Path(tmp) / target.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)


if __name__ == "__main__":
    main()
