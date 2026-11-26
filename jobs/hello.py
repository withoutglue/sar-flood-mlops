"""Day-1 smoke job: proves bundle deploy, serverless compute and UC write access."""

import platform
import sys

from pyspark.sql import SparkSession


def main(catalog: str, schema: str) -> None:
    spark = SparkSession.builder.getOrCreate()
    print(f"python={platform.python_version()}")
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
    print(spark.sql(f"SHOW SCHEMAS IN {catalog} LIKE '{schema}'").collect())


if __name__ == "__main__":
    main(catalog=sys.argv[1], schema=sys.argv[2])
