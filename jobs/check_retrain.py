"""Bundle job task: check the monitoring thresholds and request retraining if one is met.

    check_retrain.py CATALOG SCHEMA MODEL_NAME MONITORING_CONFIG

Reads the Label batch performance rows, the current Champion's latest Drift window and the
earlier `retrain_requests`, and appends one open request when there is a performance drop on
a new Label batch, an unrequested warning Drift window, a newly scored Label batch, or no
request within the retrain interval (`retrain_request`). A rerun with nothing new writes
nothing. Runs after each Label batch release and after each batch inference's drift check.
"""

import argparse
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from pyspark.sql import Row, SparkSession

from sarflood.infer import ChampionLineage
from sarflood.label_stream import LABEL_BATCH_PERFORMANCE, LabelBatchPerformanceRecord
from sarflood.monitor import DRIFT_WINDOWS, DriftWindowRecord
from sarflood.registry import champion_lineage
from sarflood.retraining import (
    RETRAIN_REQUESTS,
    MonitoringState,
    RetrainRequestRecord,
    load_retrain_thresholds,
    retrain_request,
)
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    # Spark returns TIMESTAMPs as naive datetimes in the session time zone: pin it to UTC, so
    # `_utc_row` can mark them as UTC and they compare with `now`.
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    tables = RetrainTables(spark, uc_schema)
    tables.create_if_missing()
    mlflow.set_registry_uri("databricks-uc")

    champion = champion_lineage(uc_schema.table_full_name(args.model_name))
    thresholds = load_retrain_thresholds(args.monitoring_config)
    request = retrain_request(
        tables.monitoring_state(champion),
        thresholds.retrain_interval,
        now=datetime.now(UTC),
        request_id=str(uuid.uuid4()),
    )
    if request is None:
        print(f"v{champion.model_version}: no threshold met, no retrain request")
        return
    tables.append(request)
    print(
        f"RETRAIN REQUESTED {request.request_id} for v{request.champion_version}: "
        f"reasons {request.reasons}, Label batches {request.label_batches} "
        f"(new {request.new_label_batches}), Drift window {request.drift_window_measured_at}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("monitoring_config", type=Path)
    return parser.parse_args()


class RetrainTables:
    """Reads the monitoring tables; appends to `retrain_requests`."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._performance = uc_schema.table_full_name(LABEL_BATCH_PERFORMANCE.name)
        self._windows = uc_schema.table_full_name(DRIFT_WINDOWS.name)
        self._requests = uc_schema.table_full_name(RETRAIN_REQUESTS.name)

    def create_if_missing(self) -> None:
        """All three, so the check runs before the first release or Drift window."""
        for table, full_name in (
            (LABEL_BATCH_PERFORMANCE, self._performance),
            (DRIFT_WINDOWS, self._windows),
            (RETRAIN_REQUESTS, self._requests),
        ):
            for statement in table.statements(full_name):
                self._spark.sql(statement)

    def monitoring_state(self, champion: ChampionLineage) -> MonitoringState:
        return MonitoringState(
            champion=champion,
            batch_performance=self._rows(
                f"SELECT * FROM {self._performance}", LabelBatchPerformanceRecord
            ),
            latest_drift_window=self.latest_drift_window(champion),
            requests=self._rows(f"SELECT * FROM {self._requests}", RetrainRequestRecord),
        )

    def latest_drift_window(self, champion: ChampionLineage) -> DriftWindowRecord | None:
        query = (
            f"SELECT * FROM {self._windows} "
            "WHERE model_name = :model_name AND model_version = :model_version "
            "ORDER BY measured_at DESC LIMIT 1"
        )
        params = {"model_name": champion.model_name, "model_version": champion.model_version}
        rows = self._spark.sql(query, args=params).collect()
        return DriftWindowRecord(**_utc_row(rows[0])) if rows else None

    def append(self, request: RetrainRequestRecord) -> None:
        frame = self._spark.createDataFrame([asdict(request)], ddl_for(RetrainRequestRecord))
        frame.write.mode("append").saveAsTable(self._requests)

    def _rows(self, query: str, row_type: type) -> list:
        return [row_type(**_utc_row(row)) for row in self._spark.sql(query).collect()]


def _utc_row(row: Row) -> dict:
    """The row's fields, with its naive UTC timestamps marked as UTC."""
    return {
        name: value.replace(tzinfo=UTC) if isinstance(value, datetime) else value
        for name, value in row.asDict().items()
    }


if __name__ == "__main__":
    main()
