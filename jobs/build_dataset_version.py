"""Bundle job: turn the `chips` into Patches and write a Dataset version.

    build_dataset_version.py CATALOG SCHEMA CONFIG_PATH [--measure]

With `--measure` it runs the Chip path on every Chip, prints the Patch valid-fraction
distribution per split and writes nothing; use it to choose `min_valid_fraction`. Without it,
it writes Patch files to the patches Volume, then the `patches` rows, then the
`dataset_versions` row. A rerun with the same input writes nothing.
"""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rasterio
from pyspark.sql import SparkSession

from sarflood.data.dataset_builder import (
    FILTERED_SPLITS,
    DatasetBuilder,
    PatchFiles,
    PatchSummary,
    WriteResult,
)
from sarflood.data.dataset_version import load_dataset_config
from sarflood.data.patch_tables import DATASET_VERSIONS, PATCHES, DatasetVersionRecord, PatchRecord
from sarflood.data.splits import ChipRef
from sarflood.preprocess.chips import ChipRasters, Patch
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema, Volume

CHIPS_TABLE = "chips"
VALID_FRACTION_BINS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001])


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    chip_rows = spark.table(uc_schema.table_full_name(CHIPS_TABLE)).collect()
    builder = DatasetBuilder(
        read_chip=ChipReader({row.chip_id: Path(row.label_path) for row in chip_rows}),
        store=SparkVolumeStore(spark, uc_schema),
        config=load_dataset_config(args.config),
    )
    chips = [ChipRef(row.chip_id, row.location, row.split) for row in chip_rows]
    if args.measure:
        print(valid_fraction_report(builder.measure(chips)))
    else:
        version = chips_table_version(spark, uc_schema.table_full_name(CHIPS_TABLE))
        print(write_report(builder.write(chips, chips_table_version=version)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("config", type=Path)
    parser.add_argument("--measure", action="store_true")
    return parser.parse_args()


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


def valid_fraction_report(summaries: list[PatchSummary]) -> str:
    edges = " ".join(f"{edge:.2f}" for edge in VALID_FRACTION_BINS[:-1])
    lines = [f"{len(summaries)} patches; valid_fraction histogram, bin lower edges: {edges}"]
    for split in sorted({s.split for s in summaries}):
        fractions = [s.valid_fraction for s in summaries if s.split == split]
        counts, _ = np.histogram(fractions, bins=VALID_FRACTION_BINS)
        filtered = "filtered" if split in FILTERED_SPLITS else "kept whole"
        lines.append(f"  {split:<12} n={len(fractions):<5} {counts.tolist()} ({filtered})")
    return "\n".join(lines)


def write_report(result: WriteResult) -> str:
    status = "written" if result.written else "already exists, nothing written"
    return (
        f"dataset_version {result.version_id}: {result.n_patches} patches, {status}; "
        f"per split {result.split_counts}"
    )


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


if __name__ == "__main__":
    main()
