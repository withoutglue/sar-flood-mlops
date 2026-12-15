"""Bundle job task: release Label batch N of the Label stream.

    release_label_batch.py CATALOG SCHEMA LABEL_STREAM_CONFIG BATCH_NUMBER

Plans the Label stream Chips of the configured Dataset version into fixed-size batches
(`configs/label_stream.yaml`) and appends one `label_batches` row with the Chips of batch N.
Refuses a batch already released, one released out of order, and a plan that differs from the
batches already released, so a rerun never releases a batch twice. Scoring and the retrain
check are the next tasks of the job.
"""

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from pyspark.sql import SparkSession

from sarflood.data.patch_tables import DATASET_VERSIONS, PATCHES
from sarflood.data.splits import PatchSplit
from sarflood.label_stream import (
    LABEL_BATCHES,
    LabelBatchRecord,
    LabelStreamConfig,
    LabelStreamPlan,
    load_label_stream_config,
    plan_label_batches,
    release_label_batch,
)
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    tables = LabelBatchTables(spark, UcSchema(catalog=args.catalog, name=args.schema))
    tables.create_if_missing()

    plan = tables.plan(load_label_stream_config(args.label_stream_config))
    record = release_label_batch(plan, tables.released(), args.batch_number, now=datetime.now(UTC))
    tables.append(record)
    print(
        f"RELEASED Label batch {record.batch_number} of {record.n_batches}: "
        f"{len(record.chip_ids)} Chip(s) {record.chip_ids}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("label_stream_config", type=Path)
    parser.add_argument("batch_number", type=int, help="the Label batch to release, from 1")
    return parser.parse_args()


class LabelBatchTables:
    """Reads Label stream Chips from `patches`; appends to the append-only `label_batches`."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._patches = uc_schema.table_full_name(PATCHES.name)
        self._versions = uc_schema.table_full_name(DATASET_VERSIONS.name)
        self._batches = uc_schema.table_full_name(LABEL_BATCHES.name)

    def create_if_missing(self) -> None:
        for statement in LABEL_BATCHES.statements(self._batches):
            self._spark.sql(statement)

    def plan(self, config: LabelStreamConfig) -> LabelStreamPlan:
        """The plan of the Label stream Chips of the committed Dataset version in the config."""
        query = (
            f"SELECT DISTINCT v.dataset_version, p.chip_id FROM {self._versions} v "
            f"JOIN {self._patches} p USING (dataset_version) "
            "WHERE v.name = :name AND p.split = :split"
        )
        params = {"name": config.dataset_version_name, "split": PatchSplit.LABEL_STREAM.value}
        rows = self._spark.sql(query, args=params).collect()
        if not rows:
            raise RuntimeError(f"Dataset version {config.dataset_version_name}: no Label stream")
        (dataset_version,) = {row.dataset_version for row in rows}
        chip_ids = [row.chip_id for row in rows]
        return LabelStreamPlan(dataset_version, config, plan_label_batches(chip_ids, config))

    def released(self) -> list[LabelBatchRecord]:
        rows = self._spark.sql(f"SELECT * FROM {self._batches}").collect()
        return [LabelBatchRecord(**row.asDict()) for row in rows]

    def append(self, record: LabelBatchRecord) -> None:
        frame = self._spark.createDataFrame([asdict(record)], ddl_for(LabelBatchRecord))
        frame.write.mode("append").saveAsTable(self._batches)


if __name__ == "__main__":
    main()
