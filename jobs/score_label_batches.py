"""Bundle job task: score the Champion on every released Label batch not scored yet.

    score_label_batches.py CATALOG SCHEMA MODEL_NAME MONITORING_CONFIG

For each `label_batches` row with no `label_batch_performance` row: score `@champion` per
Chip on the Patch windows of its own Dataset version for the batch's Chips (as the gate
does), pool the counts, compare with the pooled val IoU of the Champion's run, and append one
`label_batch_performance` row. A batch is scored once, by the Champion of that moment: a later
Champion may have trained on it. Refuses a batch whose Chips are not Label stream Patches in
the Champion's Dataset version, for the same reason.
"""

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from pyspark.sql import Row, SparkSession

from sarflood.data.patch_tables import PATCHES
from sarflood.data.splits import PatchSplit
from sarflood.infer import ChampionLineage
from sarflood.label_stream import (
    LABEL_BATCH_PERFORMANCE,
    LABEL_BATCHES,
    LabelBatchPerformanceRecord,
    LabelBatchRecord,
    batch_performance_record,
)
from sarflood.patch_scoring import score_patches
from sarflood.registry import champion_lineage, run_metric
from sarflood.retraining import RetrainThresholds, load_retrain_thresholds
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema

CHIPS_TABLE = "chips"
VAL_IOU_METRIC = "val_iou"  # pooled IoU on val, logged by every model run (run_logging)


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    tables = PerformanceTables(spark, uc_schema)
    tables.create_if_missing()
    mlflow.set_registry_uri("databricks-uc")

    pending = tables.unscored_batches()
    print(f"{len(pending)} released Label batch(es) not scored yet")
    if not pending:
        return
    champion = champion_lineage(uc_schema.table_full_name(args.model_name))
    thresholds = load_retrain_thresholds(args.monitoring_config)
    for batch in pending:
        record = score_batch(tables, champion, batch, thresholds)
        tables.append(record)
        print(
            f"Label batch {record.batch_number} v{record.model_version}: IoU {record.iou:.3f} "
            f"on {record.n_chips_scored} of {record.n_chips} Chip(s), val IoU "
            f"{record.champion_val_iou:.3f}, drop {record.iou_drop:+.3f} "
            f"(threshold {record.iou_drop_threshold}), warn {record.performance_drop_warn}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("monitoring_config", type=Path)
    return parser.parse_args()


def score_batch(
    tables: "PerformanceTables",
    champion: ChampionLineage,
    batch: LabelBatchRecord,
    thresholds: RetrainThresholds,
) -> LabelBatchPerformanceRecord:
    patches = tables.batch_patches(champion.dataset_version, batch)
    not_label_stream = sorted({p.chip_id for p in patches if p.split != PatchSplit.LABEL_STREAM})
    if not_label_stream:
        raise RuntimeError(
            f"Label batch {batch.batch_number}: Chips outside the Label stream of "
            f"{champion.model_name} v{champion.model_version}'s Dataset version, so it may "
            f"have trained on them: {not_label_stream}"
        )
    model = mlflow.pyfunc.load_model(f"models:/{champion.model_name}/{champion.model_version}")
    return batch_performance_record(
        batch,
        champion,
        score_patches(model.predict, patches),
        champion_val_iou=run_metric(champion.model_name, champion.model_version, VAL_IOU_METRIC),
        iou_drop_threshold=thresholds.iou_drop_threshold,
        now=datetime.now(UTC),
    )


class PerformanceTables:
    """Reads `label_batches` and Patch windows; appends to `label_batch_performance`."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._batches = uc_schema.table_full_name(LABEL_BATCHES.name)
        self._performance = uc_schema.table_full_name(LABEL_BATCH_PERFORMANCE.name)
        self._patches = uc_schema.table_full_name(PATCHES.name)
        self._chips = uc_schema.table_full_name(CHIPS_TABLE)

    def create_if_missing(self) -> None:
        for table, full_name in (
            (LABEL_BATCHES, self._batches),
            (LABEL_BATCH_PERFORMANCE, self._performance),
        ):
            for statement in table.statements(full_name):
                self._spark.sql(statement)

    def unscored_batches(self) -> list[LabelBatchRecord]:
        query = (
            f"SELECT b.* FROM {self._batches} b LEFT ANTI JOIN {self._performance} p "
            "USING (batch_number) ORDER BY b.batch_number"
        )
        return [LabelBatchRecord(**row.asDict()) for row in self._spark.sql(query).collect()]

    def batch_patches(self, dataset_version: str, batch: LabelBatchRecord) -> list[Row]:
        """The batch's Patch windows in one Dataset version with their Chip's GeoTIFF paths,
        grouped by Chip."""
        chip_params = {f"chip{i}": chip_id for i, chip_id in enumerate(batch.chip_ids)}
        query = (
            f"SELECT p.chip_id, p.split, p.row_off, p.col_off, p.patch_size, c.s1_path, "
            f"c.label_path FROM {self._patches} p JOIN {self._chips} c USING (chip_id) "
            "WHERE p.dataset_version = :dataset_version "
            f"AND p.chip_id IN ({', '.join(':' + name for name in chip_params)}) "
            "ORDER BY p.chip_id, p.row_off, p.col_off"
        )
        params = {"dataset_version": dataset_version, **chip_params}
        return self._spark.sql(query, args=params).collect()

    def append(self, record: LabelBatchPerformanceRecord) -> None:
        frame = self._spark.createDataFrame([asdict(record)], ddl_for(LabelBatchPerformanceRecord))
        frame.write.mode("append").saveAsTable(self._performance)


if __name__ == "__main__":
    main()
