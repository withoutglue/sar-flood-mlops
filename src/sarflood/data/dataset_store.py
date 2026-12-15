"""Dataset versions on Databricks: Chips read from their GeoTIFFs, Patch files in the patches
Volume, rows in the append-only Delta tables, and the manifests the trainer reads.

Shared by `build_dataset_version`, `export_dataset_manifest` and `prepare_retraining`.
"""

import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rasterio
from pyspark.sql import Row, SparkSession

from sarflood.data.dataset_builder import PatchFiles
from sarflood.data.dataset_folder import DatasetManifest
from sarflood.data.patch_tables import DATASET_VERSIONS, PATCHES, DatasetVersionRecord, PatchRecord
from sarflood.data.splits import ChipRef
from sarflood.preprocess.chips import ChipRasters, Patch
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema, Volume

CHIPS_TABLE = "chips"


def chip_rows(spark: SparkSession, uc_schema: UcSchema) -> list[Row]:
    return spark.table(uc_schema.table_full_name(CHIPS_TABLE)).collect()


def chip_refs(rows: list[Row]) -> list[ChipRef]:
    return [ChipRef(row.chip_id, row.location, row.split) for row in rows]


def chip_reader(rows: list[Row]) -> "ChipReader":
    return ChipReader({row.chip_id: Path(row.label_path) for row in rows})


class ChipReader:
    """Reads a Chip's S1, label and JRC rasters; all three sit next to each other."""

    def __init__(self, label_paths: dict[str, Path]) -> None:
        self._label_paths = label_paths

    def __call__(self, chip_id: str) -> ChipRasters:
        label_path = self._label_paths[chip_id]
        return ChipRasters(
            s1_db=_read(_sibling_layer(label_path, chip_id, "S1Hand")).astype(np.float32),
            label=_read(label_path)[0].astype(np.int16),
            permanent_water=_read(_sibling_layer(label_path, chip_id, "JRCWaterHand"))[0],
        )


class SparkVolumeStore:
    """Patch files as .npy in the patches Volume; rows in the append-only Delta tables."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._patches_table = uc_schema.table_full_name(PATCHES.name)
        self._versions_table = uc_schema.table_full_name(DATASET_VERSIONS.name)
        self._root = uc_schema.volume_path(Volume.PATCHES)

    def has_version(self, version_id: str) -> bool:
        return self._has_rows(self._versions_table, version_id)

    def count_versions(self) -> int:
        return self._spark.table(self._versions_table).count()

    def write_patch_files(self, version_id: str, patch_id: str, patch: Patch) -> PatchFiles:
        directory = self._root / version_id
        directory.mkdir(parents=True, exist_ok=True)
        files = PatchFiles(
            s1_path=str(directory / f"{patch_id}_s1.npy"),
            label_path=str(directory / f"{patch_id}_label.npy"),
        )
        _save_once(Path(files.s1_path), patch.image)
        _save_once(Path(files.label_path), patch.label)
        return files

    def has_patch_rows(self, version_id: str) -> bool:
        return self._has_rows(self._patches_table, version_id)

    def append_patch_rows(self, rows: list[PatchRecord]) -> None:
        self._append(self._patches_table, rows, PatchRecord)

    def append_version_row(self, row: DatasetVersionRecord) -> None:
        self._append(self._versions_table, [row], DatasetVersionRecord)

    def _has_rows(self, table: str, version_id: str) -> bool:
        query = f"SELECT 1 FROM {table} WHERE dataset_version = :version_id LIMIT 1"
        return bool(self._spark.sql(query, args={"version_id": version_id}).collect())

    def _append(self, table: str, rows: list, row_type: type) -> None:
        frame = self._spark.createDataFrame([asdict(row) for row in rows], ddl_for(row_type))
        frame.write.mode("append").saveAsTable(table)


def chips_table_version(spark: SparkSession, table: str) -> int:
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first().version


def export_manifest(spark: SparkSession, uc_schema: UcSchema, version: Row) -> Path:
    """Write `manifests/<name>.json` for one `dataset_versions` row; returns its path."""
    root = uc_schema.volume_path(Volume.PATCHES)
    rows = patch_rows(spark, uc_schema, version.dataset_version)
    return DatasetManifest.from_rows(root, version, rows).write(root)


def version_rows(spark: SparkSession, uc_schema: UcSchema, name: str | None) -> list[Row]:
    table = uc_schema.table_full_name(DATASET_VERSIONS.name)
    if name is None:
        return spark.sql(f"SELECT * FROM {table} ORDER BY name").collect()
    rows = spark.sql(f"SELECT * FROM {table} WHERE name = :name", args={"name": name}).collect()
    if len(rows) != 1:
        raise ValueError(f"expected one Dataset version named {name!r}, found {len(rows)}")
    return rows


def patch_rows(spark: SparkSession, uc_schema: UcSchema, version_id: str) -> list[Row]:
    table = uc_schema.table_full_name(PATCHES.name)
    query = f"SELECT * FROM {table} WHERE dataset_version = :version_id"
    return spark.sql(query, args={"version_id": version_id}).collect()


def _sibling_layer(label_path: Path, chip_id: str, layer: str) -> Path:
    return label_path.parent.parent / layer / f"{chip_id}_{layer}.tif"


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as dataset:
        return dataset.read()


def _save_once(path: Path, array: np.ndarray) -> None:
    """Write atomically; skip a file a previous run of the same version already wrote."""
    if path.exists():
        return
    partial = path.with_suffix(".partial.npy")
    np.save(partial, array)
    os.replace(partial, path)
