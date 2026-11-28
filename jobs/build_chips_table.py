"""Bundle job: rebuild the `chips` Delta table from the Sen1Floods11 files in the raw Volume."""

import sys
from collections import Counter
from dataclasses import asdict

from pyspark.sql import SparkSession

from sarflood.data.chip_catalog import ChipRecord, build_chip_records
from sarflood.ingest.sen1floods11 import VOLUME_SUBDIR
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema, Volume

CHIPS_TABLE = "chips"
STAGING_VIEW = "chips_staging"
TABLE_COMMENT = "Sen1Floods11 hand-labelled chips: split, event, footprint, file paths"


def main(uc_schema: UcSchema) -> None:
    spark = SparkSession.builder.getOrCreate()
    records = build_chip_records(uc_schema.volume_path(Volume.RAW) / VOLUME_SUBDIR)
    rows = [asdict(record) for record in records]
    spark.createDataFrame(rows, ddl_for(ChipRecord)).createOrReplaceTempView(STAGING_VIEW)
    spark.sql(create_chips_table_sql(uc_schema.table_full_name(CHIPS_TABLE)))
    print(f"{CHIPS_TABLE}: {len(records)} rows, splits {dict(Counter(r.split for r in records))}")


def create_chips_table_sql(table: str) -> str:
    return f"""
        CREATE OR REPLACE TABLE {table}
        COMMENT '{TABLE_COMMENT}'
        AS SELECT * EXCEPT (footprint_wkt), ST_GeomFromWKT(footprint_wkt, 4326) AS footprint
        FROM {STAGING_VIEW}
    """


if __name__ == "__main__":
    main(UcSchema(catalog=sys.argv[1], name=sys.argv[2]))
