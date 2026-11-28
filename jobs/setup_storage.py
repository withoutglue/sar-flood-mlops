"""Idempotent storage setup: schema + UC Volumes for one environment."""

import sys

from pyspark.sql import SparkSession

VOLUMES = {
    "raw": "Source data as downloaded (Sen1Floods11, raw scenes)",
    "patches": "Model-ready 256x256 patches and masks",
    "landing": "Inference input: sigma0 dB GeoTIFFs (VV, VH), EPSG:4326, 10 m",
}


def main(catalog: str, schema: str) -> None:
    spark = SparkSession.builder.getOrCreate()
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
    for volume, comment in VOLUMES.items():
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume} COMMENT '{comment}'")
    print_volumes(spark, catalog, schema)


def print_volumes(spark: SparkSession, catalog: str, schema: str) -> None:
    for row in spark.sql(f"SHOW VOLUMES IN {catalog}.{schema}").collect():
        print(f"/Volumes/{catalog}/{schema}/{row.volume_name}")


if __name__ == "__main__":
    main(catalog=sys.argv[1], schema=sys.argv[2])
