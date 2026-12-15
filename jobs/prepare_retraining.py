"""Bundle job task: plan a retraining run and write the Dataset version it trains on.

    prepare_retraining.py CATALOG SCHEMA MODEL_NAME MONITORING_CONFIG

Reads the open `retrain_requests` (`plan_retraining`). With none, it sets the task value
`retrain` to false and the job skips the rest. Otherwise it picks the warm start: the
Champion when it is a U-Net, else `retraining.pinned_warm_start_version`. It writes a new
Dataset version: the warm start's Dataset version config with the Chips of every requested
Label batch moved into train (`retrain_dataset_config`), and that version's manifest. A rerun
finds both written and writes nothing. Task values for the next tasks: `retrain`,
`dataset_version_name`, `warm_start_version`, `request_ids` (comma-joined).
"""

import argparse
from pathlib import Path

import mlflow
from databricks.sdk.runtime import dbutils
from pyspark.sql import Row, SparkSession

from sarflood.data.dataset_builder import DatasetBuilder
from sarflood.data.dataset_store import (
    CHIPS_TABLE,
    SparkVolumeStore,
    chip_reader,
    chip_refs,
    chip_rows,
    chips_table_version,
    export_manifest,
)
from sarflood.data.dataset_version import DatasetConfig, dataset_config_from_json
from sarflood.data.patch_tables import DATASET_VERSIONS
from sarflood.label_stream import LABEL_BATCHES, LabelBatchRecord
from sarflood.registry import champion_lineage, run_param, version_lineage
from sarflood.retraining import (
    RETRAIN_REQUESTS,
    RetrainingPlan,
    RetrainRequestRecord,
    load_retrain_thresholds,
    plan_retraining,
    retrain_dataset_config,
    warm_start_version,
)
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    mlflow.set_registry_uri("databricks-uc")
    model_name = uc_schema.table_full_name(args.model_name)

    plan = plan_retraining(retrain_requests(spark, uc_schema), released_batches(spark, uc_schema))
    if plan is None:
        print("no open retrain request: nothing to retrain")
        set_task_values(retrain="false")
        return
    print(f"retrain requests {plan.request_ids}: Label batches {plan.label_batches}")

    warm_start = pick_warm_start(model_name, args.monitoring_config)
    version = write_retrain_dataset(spark, uc_schema, model_name, warm_start, plan)
    set_task_values(
        retrain="true",
        dataset_version_name=version.name,
        warm_start_version=warm_start,
        request_ids=",".join(plan.request_ids),
    )


def write_retrain_dataset(
    spark: SparkSession, uc_schema: UcSchema, model_name: str, warm_start: str, plan: RetrainingPlan
) -> Row:
    """The warm start's Dataset version with the planned Chips in train, and its manifest."""
    base = version_lineage(model_name, warm_start).dataset_version
    config = retrain_dataset_config(base_config(spark, uc_schema, base), plan)
    version = write_dataset_version(spark, uc_schema, config)
    print(
        f"Dataset version {version.name} ({version.dataset_version}) from {base}: {plan_note(plan)}"
    )
    print(f"manifest {export_manifest(spark, uc_schema, version)}")
    return version


def set_task_values(**values: str) -> None:
    for key, value in values.items():
        dbutils.jobs.taskValues.set(key, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("monitoring_config", type=Path)
    return parser.parse_args()


def retrain_requests(spark: SparkSession, uc_schema: UcSchema) -> list[RetrainRequestRecord]:
    table = uc_schema.table_full_name(RETRAIN_REQUESTS.name)
    return [RetrainRequestRecord(**row.asDict()) for row in spark.table(table).collect()]


def released_batches(spark: SparkSession, uc_schema: UcSchema) -> list[LabelBatchRecord]:
    table = uc_schema.table_full_name(LABEL_BATCHES.name)
    return [LabelBatchRecord(**row.asDict()) for row in spark.table(table).collect()]


def pick_warm_start(model_name: str, monitoring_config: Path) -> str:
    champion = champion_lineage(model_name).model_version
    model_type = run_param(model_name, champion, "model_type")
    pinned = load_retrain_thresholds(monitoring_config).pinned_warm_start_version
    version = warm_start_version(champion, model_type, pinned)
    print(f"Champion v{champion} ({model_type}): fine-tuning v{version}")
    return version


def base_config(spark: SparkSession, uc_schema: UcSchema, dataset_version: str) -> DatasetConfig:
    row = version_row(spark, uc_schema, dataset_version)
    if row is None:
        raise RuntimeError(f"no committed Dataset version {dataset_version}")
    return dataset_config_from_json(row.config_json)


def write_dataset_version(spark: SparkSession, uc_schema: UcSchema, config: DatasetConfig) -> Row:
    """Write it, or find it written by an earlier run; its `dataset_versions` row."""
    rows = chip_rows(spark, uc_schema)
    builder = DatasetBuilder(chip_reader(rows), SparkVolumeStore(spark, uc_schema), config)
    table_version = chips_table_version(spark, uc_schema.table_full_name(CHIPS_TABLE))
    result = builder.write(chip_refs(rows), chips_table_version=table_version)
    print(f"{'written' if result.written else 'already written'}: per split {result.split_counts}")
    return version_row(spark, uc_schema, result.version_id)


def version_row(spark: SparkSession, uc_schema: UcSchema, dataset_version: str) -> Row | None:
    table = uc_schema.table_full_name(DATASET_VERSIONS.name)
    query = f"SELECT * FROM {table} WHERE dataset_version = :version"
    rows = spark.sql(query, args={"version": dataset_version}).collect()
    return rows[0] if rows else None


def plan_note(plan: RetrainingPlan) -> str:
    return f"{len(plan.chip_ids)} Label stream Chip(s) of batches {plan.label_batches} in train"


if __name__ == "__main__":
    main()
