"""Bundle job: write Dataset version manifests into the patches Volume.

    export_dataset_manifest.py CATALOG SCHEMA [DATASET_VERSION_NAME]

Writes `manifests/<name>.json` beside the Patch files, so the U-Net trainer can read a
Dataset version as a folder anywhere (Volume, laptop copy, Roihu). Without a name it covers
every committed Dataset version; it runs after each build_dataset_version. A manifest that
exists is checked to have the same content, never changed.
"""

import argparse

from pyspark.sql import Row, SparkSession

from sarflood.data.dataset_folder import DatasetManifest
from sarflood.data.patch_tables import DATASET_VERSIONS, PATCHES
from sarflood.storage import UcSchema, Volume


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    root = uc_schema.volume_path(Volume.PATCHES)
    for version in version_rows(spark, uc_schema, args.dataset_version_name):
        rows = patch_rows(spark, uc_schema, version.dataset_version)
        path = DatasetManifest.from_rows(root, version, rows).write(root)
        print(f"Dataset version {version.name}: {len(rows)} Patches -> {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("dataset_version_name", nargs="?", help="e.g. v1; default: all")
    return parser.parse_args()


def version_rows(spark: SparkSession, uc_schema: UcSchema, name: str | None) -> list[Row]:
    table = uc_schema.table_full_name(DATASET_VERSIONS.name)
    if name is None:
        return spark.sql(f"SELECT * FROM {table} ORDER BY name").collect()
    rows = spark.sql(f"SELECT * FROM {table} WHERE name = :name", args={"name": name}).collect()
    if len(rows) != 1:
        raise ValueError(f"expected one Dataset version named {name!r}, found {len(rows)}")
    return rows


def patch_rows(spark: SparkSession, uc_schema: UcSchema, version_id: str) -> list[Row]:
    table = uc_schema.table_full_name(PATCHES.name)
    query = f"SELECT * FROM {table} WHERE dataset_version = :version_id"
    return spark.sql(query, args={"version_id": version_id}).collect()


if __name__ == "__main__":
    main()
