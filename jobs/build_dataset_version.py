"""Bundle job: turn the `chips` into Patches and write a Dataset version.

    build_dataset_version.py CATALOG SCHEMA CONFIG_PATH [--measure]

With `--measure` it runs the Chip path on every Chip, prints the Patch valid-fraction
distribution per split and writes nothing; use it to choose `min_valid_fraction`. Without it,
it writes Patch files to the patches Volume, then the `patches` rows, then the
`dataset_versions` row. A rerun with the same input writes nothing.
"""

import argparse
from pathlib import Path

import numpy as np
from pyspark.sql import SparkSession

from sarflood.data.dataset_builder import FILTERED_SPLITS, DatasetBuilder, PatchSummary, WriteResult
from sarflood.data.dataset_store import (
    CHIPS_TABLE,
    SparkVolumeStore,
    chip_reader,
    chip_refs,
    chip_rows,
    chips_table_version,
)
from sarflood.data.dataset_version import load_dataset_config
from sarflood.storage import UcSchema

VALID_FRACTION_BINS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001])


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    rows = chip_rows(spark, uc_schema)
    builder = DatasetBuilder(
        read_chip=chip_reader(rows),
        store=SparkVolumeStore(spark, uc_schema),
        config=load_dataset_config(args.config),
    )
    chips = chip_refs(rows)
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


if __name__ == "__main__":
    main()
