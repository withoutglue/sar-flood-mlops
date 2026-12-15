"""Bundle job task: close the retrain requests a retraining run answered.

    close_retrain_requests.py CATALOG SCHEMA MODEL_NAME REQUEST_IDS

REQUEST_IDS is comma-joined, from `prepare_retraining`. Finds the newest model version tagged
with exactly those requests (`fine_tune` tags it) and its gate decision (`evaluation_gate`
tags it), and marks each request done with that version and decision (`closed_requests`).
Requests written while the run went on stay open for the next run. A rerun changes nothing.
"""

import argparse
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from sarflood.registry import GATE_DECISION_TAG, versions_tagged
from sarflood.retraining import (
    RETRAIN_REQUESTS,
    RETRAIN_REQUESTS_TAG,
    RetrainRequestRecord,
    closed_requests,
)
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    mlflow.set_registry_uri("databricks-uc")
    model_name = uc_schema.table_full_name(args.model_name)
    table = uc_schema.table_full_name(RETRAIN_REQUESTS.name)

    version, decision = retrained_version(MlflowClient(), model_name, args.request_ids)
    requests = [RetrainRequestRecord(**row.asDict()) for row in spark.table(table).collect()]
    closing = closed_requests(
        requests, args.request_ids.split(","), version, decision, datetime.now(UTC)
    )
    for request in closing:
        close_in_table(spark, table, request)
    print(
        f"CLOSED {[r.request_id for r in closing]} with v{version} ({decision}); "
        f"{len(args.request_ids.split(',')) - len(closing)} already closed"
    )


def close_in_table(spark: SparkSession, table: str, request: RetrainRequestRecord) -> None:
    """Write one closed request over its open row; a row closed meanwhile is left alone."""
    spark.sql(
        f"UPDATE {table} SET status = :status, result_model_version = :version, "
        "gate_decision = :decision, closed_at = CAST(:closed_at AS TIMESTAMP) "
        "WHERE request_id = :request_id AND status = 'open'",
        args={
            "status": request.status,
            "version": request.result_model_version,
            "decision": request.gate_decision,
            "closed_at": request.closed_at.isoformat(),
            "request_id": request.request_id,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("request_ids", help="comma-joined, as fine_tune tagged them")
    return parser.parse_args()


def retrained_version(client: MlflowClient, model_name: str, request_ids: str) -> tuple[str, str]:
    """The newest version tagged with these requests, and its gate decision."""
    versions = versions_tagged(client, model_name, RETRAIN_REQUESTS_TAG, request_ids)
    if not versions:
        raise RuntimeError(f"{model_name}: no version tagged {RETRAIN_REQUESTS_TAG}={request_ids}")
    version = max(versions, key=int)
    tags = client.get_model_version(model_name, version).tags
    if GATE_DECISION_TAG not in tags:
        raise RuntimeError(f"{model_name} v{version}: not gated yet; run the Evaluation gate")
    return version, tags[GATE_DECISION_TAG]


if __name__ == "__main__":
    main()
