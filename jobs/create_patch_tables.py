"""Bundle job: create the empty append-only `patches` and `dataset_versions` tables.

Safe to rerun: tables are created only if missing, and CHECK constraints are re-applied.
"""

import sys

from pyspark.sql import SparkSession

from sarflood.data.patch_tables import APPEND_ONLY_TABLES
from sarflood.storage import UcSchema


def main(uc_schema: UcSchema) -> None:
    spark = SparkSession.builder.getOrCreate()
    for table in APPEND_ONLY_TABLES:
        full_name = uc_schema.table_full_name(table.name)
        for statement in table.statements(full_name):
            spark.sql(statement)
        print(f"{full_name}: {spark.table(full_name).count()} rows, {len(table.checks)} checks")


if __name__ == "__main__":
    main(UcSchema(catalog=sys.argv[1], name=sys.argv[2]))
