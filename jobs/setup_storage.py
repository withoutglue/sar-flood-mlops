"""Bundle job: idempotently create the schema and all UC Volumes for one environment."""

import sys

from pyspark.sql import SparkSession

from sarflood.storage import UcSchema, Volume


def main(uc_schema: UcSchema) -> None:
    spark = SparkSession.builder.getOrCreate()
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {uc_schema.full_name}")
    for volume in Volume:
        spark.sql(
            f"CREATE VOLUME IF NOT EXISTS {uc_schema.volume_full_name(volume)} "
            f"COMMENT '{volume.comment}'"
        )
        print(uc_schema.volume_path(volume))


if __name__ == "__main__":
    main(UcSchema(catalog=sys.argv[1], name=sys.argv[2]))
