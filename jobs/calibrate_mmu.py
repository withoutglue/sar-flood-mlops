"""Bundle job: choose the minimum mapping unit (MMU) of the Flood extent for one model version.

    calibrate_mmu.py CATALOG SCHEMA MODEL_NAME FLOOD_EXTENT_CONFIG [--version V]
                     [--candidates 1 5 10 25 50 100 200 500]

The model version is the Champion unless `--version` is given. Every val and Test split Chip
of its Dataset version goes whole (512 x 512) through its pyfunc. Permanent water comes from
the production path (JRC GSW at the config's `min_occurrence`, tiles cached in the `raw`
Volume), the same mask for prediction and reference, so only the MMU changes between
candidates. The Bolivia set and the Label stream are never read.

Appends one `flood_calibrations` row: the MMU with the highest pooled val flood IoU (the
smaller on a tie), and every candidate's val and Test split IoU and area bias. The
`flood_extent` task uses the latest row per model version from its next run.
"""

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import mlflow
import numpy as np
import rasterio
from pyspark.sql import Row, SparkSession

from sarflood.data.patch_tables import PATCHES
from sarflood.flood_extent import load_flood_extent_config
from sarflood.infer import ChampionLineage, Predictor
from sarflood.ingest.jrc_gsw import GSW_VERSION, PermanentWaterSource
from sarflood.mmu_calibration import (
    CALIBRATION_SPLITS,
    FLOOD_CALIBRATIONS,
    CandidateMetrics,
    ChipFloodLabels,
    FloodCalibrationRecord,
    candidate_metrics,
    flood_calibration_record,
)
from sarflood.registry import champion_lineage, version_lineage
from sarflood.scene import SceneContractError, read_scene
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema, Volume

CHIPS_TABLE = "chips"
DEFAULT_CANDIDATES = [1, 5, 10, 25, 50, 100, 200, 500]
CHIP_PIXELS = 512 * 512
EDGE_NOTE = (
    f"A Chip has {CHIP_PIXELS} px and cuts flood regions at its edge, so a region looks smaller "
    "than on a Scene: candidates of hundreds of px and more are tested poorly."
)


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    config = load_flood_extent_config(args.flood_extent_config)
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    mlflow.set_registry_uri("databricks-uc")
    lineage = model_lineage(uc_schema.table_full_name(args.model_name), args.version)

    chips = calibration_chips(spark, uc_schema, lineage.dataset_version)
    print(
        f"{lineage.model_name} v{lineage.model_version}, Dataset version "
        f"{lineage.dataset_version[:8]}: {dict(Counter(chip.split for chip in chips))} Chip(s); "
        f"{GSW_VERSION}, occurrence >= {config.min_occurrence}; candidates {args.candidates} px"
    )
    raw_volume = uc_schema.volume_path(Volume.RAW)
    gsw = PermanentWaterSource.from_raw_volume(raw_volume, config.min_occurrence)
    model = mlflow.pyfunc.load_model(f"models:/{lineage.model_name}/{lineage.model_version}")
    calibration = candidate_metrics(chip_flood_labels(chips, model.predict, gsw), args.candidates)
    record = flood_calibration_record(lineage, config, calibration)
    print_table(calibration.candidates, record)
    append(spark, uc_schema, record)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("flood_extent_config", type=Path)
    parser.add_argument("--version", help="model version to calibrate; default the Champion")
    parser.add_argument("--candidates", type=int, nargs="+", default=DEFAULT_CANDIDATES)
    return parser.parse_args()


def model_lineage(model_name: str, version: str | None) -> ChampionLineage:
    return version_lineage(model_name, version) if version else champion_lineage(model_name)


def calibration_chips(spark: SparkSession, uc_schema: UcSchema, dataset_version: str) -> list[Row]:
    """Chip GeoTIFFs (backscatter and LabelHand) of the val and Test splits. The `patches`
    paths are Patch arrays, so the Chip paths come from `chips`."""
    patches = uc_schema.table_full_name(PATCHES.name)
    chips = uc_schema.table_full_name(CHIPS_TABLE)
    query = (
        f"SELECT DISTINCT p.chip_id, p.split, c.s1_path, c.label_path FROM {patches} p "
        f"JOIN {chips} c USING (chip_id) "
        "WHERE p.dataset_version = :dataset_version AND p.split IN (:val, :test) "
        "ORDER BY p.chip_id"
    )
    val, test = CALIBRATION_SPLITS
    params = {"dataset_version": dataset_version, "val": val.value, "test": test.value}
    return spark.sql(query, args=params).collect()


def chip_flood_labels(
    chips: list[Row], predict: Predictor, gsw: PermanentWaterSource
) -> Iterator[ChipFloodLabels]:
    """Each Chip's Water mask, label and Permanent water, one Chip in memory at a time."""
    for chip in chips:
        try:
            scene = read_scene(Path(chip.s1_path))
        except SceneContractError as error:
            print(f"SKIPPED {error}")
            continue
        water_mask = np.asarray(predict(scene.read()[np.newaxis]))[0]
        with rasterio.open(chip.label_path) as dataset:
            label = dataset.read(1).astype(np.int16)
        if label.shape != water_mask.shape:
            raise ValueError(f"{chip.chip_id}: label {label.shape} != Chip {water_mask.shape}")
        permanent = gsw.on_grid(scene.transform, scene.shape)
        yield ChipFloodLabels(chip.split, water_mask, label, permanent)


def print_table(metrics: list[CandidateMetrics], record: FloodCalibrationRecord) -> None:
    print(f"{'MMU px':>7} {'val IoU':>8} {'val bias':>9} {'Test IoU':>9} {'Test bias':>10}")
    for m in metrics:
        chosen = "  <- chosen" if m.min_mapping_unit_px == record.min_mapping_unit_px else ""
        print(
            f"{m.min_mapping_unit_px:>7} {m.val_iou:>8.3f} {m.val_area_bias:>9.3f} "
            f"{m.test_iou:>9.3f} {m.test_area_bias:>10.3f}{chosen}"
        )
    print(f"{record.n_val_chips} val, {record.n_test_chips} Test Chip(s). {EDGE_NOTE}")


def append(spark: SparkSession, uc_schema: UcSchema, record: FloodCalibrationRecord) -> None:
    full_name = uc_schema.table_full_name(FLOOD_CALIBRATIONS.name)
    for statement in FLOOD_CALIBRATIONS.statements(full_name):
        spark.sql(statement)
    frame = spark.createDataFrame([asdict(record)], ddl_for(FloodCalibrationRecord))
    frame.write.mode("append").saveAsTable(full_name)
    print(f"appended to {full_name}: v{record.model_version} uses {record.min_mapping_unit_px} px")


if __name__ == "__main__":
    main()
