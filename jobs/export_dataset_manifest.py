"""Bundle job: write Dataset version manifests into the patches Volume.

    export_dataset_manifest.py CATALOG SCHEMA [DATASET_VERSION_NAME]

Writes `manifests/<name>.json` beside the Patch files, so the U-Net trainer can read a
Dataset version as a folder anywhere (Volume, laptop copy, Roihu). Without a name it covers
every committed Dataset version; it runs after each build_dataset_version. A manifest that
exists is checked to have the same content, never changed.
"""

import argparse

from pyspark.sql import SparkSession

from sarflood.data.dataset_store import export_manifest, version_rows
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    for version in version_rows(spark, uc_schema, args.dataset_version_name):
        path = export_manifest(spark, uc_schema, version)
        print(f"Dataset version {version.name} ({version.n_patches} Patches) -> {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("dataset_version_name", nargs="?", help="e.g. v1; default: all")
    return parser.parse_args()


if __name__ == "__main__":
    main()
