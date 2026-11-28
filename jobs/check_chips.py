"""Bundle job: run raster checks on every row of `chips` and rebuild the `chip_checks` table."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from pyspark.sql import SparkSession

from sarflood.data.chip_checks import Check, ChipCheckResult, ChipFiles, check_chip
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema

CHIPS_TABLE = "chips"
CHECKS_TABLE = "chip_checks"
STAGING_VIEW = "chip_checks_staging"
TABLE_COMMENT = "Raster sanity checks per chip; filter on `passed` or `failed_checks`"
READ_WORKERS = 8


def main(uc_schema: UcSchema) -> None:
    spark = SparkSession.builder.getOrCreate()
    chip_files = read_chip_files(spark, uc_schema.table_full_name(CHIPS_TABLE))
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        results = list(pool.map(check_chip, chip_files))
    rows = [asdict(result) for result in results]
    spark.createDataFrame(rows, ddl_for(ChipCheckResult)).createOrReplaceTempView(STAGING_VIEW)
    spark.sql(create_checks_table_sql(uc_schema.table_full_name(CHECKS_TABLE)))
    print(summarize(results))


def read_chip_files(spark: SparkSession, chips_table: str) -> list[ChipFiles]:
    rows = spark.table(chips_table).select("chip_id", "s1_path", "label_path").collect()
    return [ChipFiles(row.chip_id, Path(row.s1_path), Path(row.label_path)) for row in rows]


def create_checks_table_sql(table: str) -> str:
    check_flags = ", ".join(
        f"NOT array_contains(failed_checks, '{check}') AS {check}_ok" for check in Check
    )
    return f"""
        CREATE OR REPLACE TABLE {table}
        COMMENT '{TABLE_COMMENT}'
        AS SELECT chip_id, size(failed_checks) = 0 AS passed, {check_flags},
                  failed_checks, valid_fraction, db_p5, db_p95,
                  current_timestamp() AS checked_at
        FROM {STAGING_VIEW}
    """


def summarize(results: list[ChipCheckResult]) -> str:
    passed = sum(not result.failed_checks for result in results)
    failures = Counter(str(check) for result in results for check in result.failed_checks)
    fractions = sorted(result.valid_fraction for result in results)
    median_valid = fractions[len(fractions) // 2]
    return (
        f"{CHECKS_TABLE}: {passed}/{len(results)} passed, failures {dict(failures)}, "
        f"median valid_fraction {median_valid:.3f}"
    )


if __name__ == "__main__":
    main(UcSchema(catalog=sys.argv[1], name=sys.argv[2]))
