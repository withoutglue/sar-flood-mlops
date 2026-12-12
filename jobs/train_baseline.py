"""Bundle job: fit and score the Otsu Baseline on a Dataset version, log it, make it Champion.

    train_baseline.py CATALOG SCHEMA DATASET_VERSION_NAME MODEL_NAME

Fits one VH threshold on the training Patches, whose per-channel histograms are also logged
as the Drift reference. Scores per Chip on val, the Bolivia set and the Test split. Logs the
pyfunc (Chip path inside) to the UC model CATALOG.SCHEMA.MODEL_NAME. Sets `@champion` only if
no Champion exists yet, so a rerun never replaces a better model. Finally loads `@champion`
and predicts on one Bolivia Chip.
"""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass

import mlflow
import numpy as np
import rasterio
from mlflow import MlflowClient
from pyspark.sql import Row, SparkSession

from sarflood.data.dataset_folder import DatasetManifest
from sarflood.data.dataset_version import load_chip_path_config
from sarflood.data.patch_tables import DATASET_VERSIONS, PATCHES
from sarflood.data.splits import PatchSplit
from sarflood.drift_reference import ARTIFACT_NAME as DRIFT_REFERENCE_ARTIFACT
from sarflood.drift_reference import BackscatterHistogram
from sarflood.evaluate import PatchPrediction, score_chips
from sarflood.models.baseline import OtsuBaseline
from sarflood.models.pyfunc import NO_DATA, WATER, WaterMaskModel, pyfunc_spec
from sarflood.preprocess.chips import CHANNELS
from sarflood.run_logging import log_dataset, log_scores
from sarflood.storage import UcSchema, Volume

CHIPS_TABLE = "chips"
EXPERIMENT_NAME = "sarflood"
CHAMPION = "champion"
SCORED_SPLITS = (PatchSplit.VAL, PatchSplit.BOLIVIA, PatchSplit.TEST)


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    run = fit_baseline(DatasetTables(spark, uc_schema), args.dataset_version_name)

    use_databricks_mlflow(spark)
    model_name = uc_schema.table_full_name(args.model_name)
    registered_version = log_run(run, model_name)
    if promote_if_no_champion(model_name, registered_version):
        require_champion_matches(model_name, run.model, run.sample_chip)
    check_champion(model_name, run.sample_chip)


@dataclass(frozen=True)
class BaselineRun:
    """Everything one Baseline run logs."""

    manifest: DatasetManifest
    patches: list[Row]
    drift_reference: BackscatterHistogram
    model: WaterMaskModel
    sample_chip: np.ndarray

    @property
    def baseline(self) -> OtsuBaseline:
        return self.model.segmenter


def fit_baseline(tables: "DatasetTables", dataset_version_name: str) -> BaselineRun:
    version = tables.version_row(dataset_version_name)
    patches = tables.patch_rows(version.dataset_version)
    drift_reference = training_histogram(patches)
    chip_path = load_chip_path_config(version.config_json)
    return BaselineRun(
        manifest=DatasetManifest.from_rows(tables.patches_root, version, patches),
        patches=patches,
        drift_reference=drift_reference,
        model=WaterMaskModel(OtsuBaseline.fit(drift_reference), chip_path),
        sample_chip=tables.read_sample_chip(patches),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("dataset_version_name", help="e.g. v1")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    return parser.parse_args()


class DatasetTables:
    """Reads a Dataset version, its Patch rows and the source Chips from UC tables."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._uc_schema = uc_schema
        self.patches_root = uc_schema.volume_path(Volume.PATCHES)

    def version_row(self, name: str) -> Row:
        table = self._uc_schema.table_full_name(DATASET_VERSIONS.name)
        rows = self._query(f"SELECT * FROM {table} WHERE name = :name", name=name)
        if len(rows) != 1:
            raise ValueError(f"expected one Dataset version named {name!r}, found {len(rows)}")
        return rows[0]

    def patch_rows(self, version_id: str) -> list[Row]:
        table = self._uc_schema.table_full_name(PATCHES.name)
        query = f"SELECT * FROM {table} WHERE dataset_version = :version_id ORDER BY patch_id"
        return self._query(query, version_id=version_id)

    def read_sample_chip(self, patches: list[Row]) -> np.ndarray:
        """One Bolivia Chip as (1, 2, rows, cols) sigma0 dB: signature sample and check input."""
        chip_id = next(_in_splits(patches, (PatchSplit.BOLIVIA,))).chip_id
        table = self._uc_schema.table_full_name(CHIPS_TABLE)
        (row,) = self._query(f"SELECT s1_path FROM {table} WHERE chip_id = :id", id=chip_id)
        with rasterio.open(row.s1_path) as dataset:
            return dataset.read().astype(np.float32)[None]

    def _query(self, sql: str, **params: str) -> list[Row]:
        return self._spark.sql(sql, args=params).collect()


def training_histogram(patches: list[Row]) -> BackscatterHistogram:
    """Per-channel histogram of the training Patches: the Otsu input and the Drift reference."""
    rows = _in_splits(patches, (PatchSplit.TRAIN,))
    return BackscatterHistogram.of_patches(_load_patch(row) for row in rows)


def predict_patches(baseline: OtsuBaseline, patches: list[Row]) -> Iterator[PatchPrediction]:
    for row in _in_splits(patches, SCORED_SPLITS):
        image, label = _load_patch(row)
        water = baseline.predict_water(image[None])[0]
        yield PatchPrediction(row.chip_id, row.split, water.astype(np.uint8), label)


def use_databricks_mlflow(spark: SparkSession) -> None:
    user = spark.sql("SELECT current_user()").first()[0]
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(f"/Users/{user}/{EXPERIMENT_NAME}")


def log_run(run: BaselineRun, model_name: str) -> str:
    """Log dataset, Drift reference, scores and the pyfunc; return the registered version."""
    with mlflow.start_run(run_name=f"baseline-otsu-{run.manifest.name}"):
        log_dataset(run.manifest)
        mlflow.log_params({"model_type": "otsu_vh", "vh_threshold": run.baseline.vh_threshold})
        mlflow.log_dict(run.drift_reference.to_dict(), DRIFT_REFERENCE_ARTIFACT)
        log_scores(score_chips(predict_patches(run.baseline, run.patches)))
        model_info = mlflow.pyfunc.log_model(
            name="model",
            registered_model_name=model_name,
            **pyfunc_spec(run.model, run.sample_chip),
        )
    return model_info.registered_model_version


def promote_if_no_champion(model_name: str, version: str) -> bool:
    """Set @champion to this version only when the alias is unset; never replace a Champion."""
    client = MlflowClient()
    aliases = client.get_registered_model(model_name).aliases
    if CHAMPION in aliases:
        print(f"@{CHAMPION} is already v{aliases[CHAMPION]}; v{version} registered, unchanged")
        return False
    client.set_registered_model_alias(model_name, CHAMPION, version)
    print(f"{model_name} v{version} set as @{CHAMPION}")
    return True


def require_champion_matches(model_name: str, model: WaterMaskModel, chip: np.ndarray) -> None:
    if not np.array_equal(_predict_champion(model_name, chip), model.predict(None, chip)):
        raise RuntimeError(f"@{CHAMPION} predictions differ from the logged model")


def check_champion(model_name: str, chip: np.ndarray) -> None:
    """Load @champion by alias and predict on one Chip."""
    mask = _predict_champion(model_name, chip)
    if mask.shape != chip.shape[:1] + chip.shape[2:]:
        raise RuntimeError(f"@{CHAMPION} returned shape {mask.shape} for input {chip.shape}")
    water = float((mask == WATER).sum() / max((mask != NO_DATA).sum(), 1))
    print(f"@{CHAMPION} OK on one Chip: shape {mask.shape}, water fraction {water:.3f}")


def _predict_champion(model_name: str, chip: np.ndarray) -> np.ndarray:
    return mlflow.pyfunc.load_model(f"models:/{model_name}@{CHAMPION}").predict(chip)


def _in_splits(patches: list[Row], splits: tuple[PatchSplit, ...]) -> Iterator[Row]:
    return (row for row in patches if row.split in splits)


def _load_patch(row: Row) -> tuple[np.ndarray, np.ndarray]:
    image = np.load(row.s1_path)
    if image.shape[0] != len(CHANNELS):
        raise ValueError(f"{row.patch_id}: expected {len(CHANNELS)} channels, got {image.shape}")
    return image, np.load(row.label_path)


if __name__ == "__main__":
    main()
