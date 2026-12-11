"""Bundle job: set the PSI warn threshold from Chips the Champion was not trained on.

    calibrate_psi.py CATALOG SCHEMA MODEL_NAME [--quantile 0.95] [--offset-db 4.0]

Every Chip of the Champion's Dataset version outside the train split (val, Test split,
Bolivia set, Label stream) goes through the same steps as a Scene in `monitor_drift`. Its
highest PSI over the channels is compared with the Drift reference. The threshold is the
`quantile` of those values: what PSI looks like without drift. Each Chip is also measured
with `offset_db` added, to show whether that threshold catches a shift of that size.
Read-only: prints the result, writes nothing.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
from pyspark.sql import Row, SparkSession

from sarflood.data.patch_tables import PATCHES
from sarflood.data.splits import PatchSplit
from sarflood.drift_reference import BackscatterHistogram
from sarflood.monitor import calibrate_psi_threshold, input_drift, scene_histogram
from sarflood.preprocess.chips import ChipPathConfig
from sarflood.registry import champion_lineage, drift_inputs
from sarflood.scene import SceneContractError, read_scene
from sarflood.storage import UcSchema

PERCENTILES = (50, 90, 95, 99, 100)
SHOWN_HIGHEST = 10
CHIPS_TABLE = "chips"
STARTING_THRESHOLD = 0.2  # the ticket's starting value, for comparison


@dataclass(frozen=True)
class ChipPsi:
    chip_id: str
    split: str
    psi: float  # highest over the channels
    shifted_psi: float


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    mlflow.set_registry_uri("databricks-uc")
    lineage = champion_lineage(uc_schema.table_full_name(args.model_name))
    reference, chip_path = drift_inputs(lineage.model_name, lineage.model_version)

    chips = held_out_chips(spark, uc_schema, lineage.dataset_version)
    print(
        f"v{lineage.model_version}, Dataset version {lineage.dataset_version[:8]}: "
        f"{len(chips)} held-out Chip(s), shift +{args.offset_db} dB"
    )
    measured = [
        result
        for chip in chips
        if (result := measure_chip(chip, reference, chip_path, args.offset_db)) is not None
    ]
    if not measured:
        raise RuntimeError("no held-out Chip could be measured; see the SKIPPED lines above")
    report(measured, args.quantile)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--offset-db", type=float, default=4.0)
    return parser.parse_args()


def held_out_chips(spark: SparkSession, uc_schema: UcSchema, dataset_version: str) -> list[Row]:
    """Chip GeoTIFFs with a held-out split. `patches.s1_path` is the Patch array, not the Chip."""
    patches = uc_schema.table_full_name(PATCHES.name)
    chips = uc_schema.table_full_name(CHIPS_TABLE)
    query = (
        f"SELECT DISTINCT p.chip_id, p.split, c.s1_path FROM {patches} p "
        f"JOIN {chips} c USING (chip_id) "
        "WHERE p.dataset_version = :dataset_version AND p.split != :train ORDER BY p.chip_id"
    )
    params = {"dataset_version": dataset_version, "train": PatchSplit.TRAIN.value}
    return spark.sql(query, args=params).collect()


def measure_chip(
    chip: Row, reference: BackscatterHistogram, chip_path: ChipPathConfig, offset_db: float
) -> ChipPsi | None:
    """The Chip's highest channel PSI as it is and shifted; None if it is not a valid Scene."""
    try:
        db = read_scene(Path(chip.s1_path)).db
    except SceneContractError as error:
        print(f"SKIPPED {error}")
        return None
    psi = _highest_psi(db, reference, chip_path)
    shifted = _highest_psi(db + np.float32(offset_db), reference, chip_path)
    if psi is None or shifted is None:
        print(f"SKIPPED {chip.chip_id}: no valid pixel")
        return None
    return ChipPsi(chip.chip_id, chip.split, psi, shifted)


def _highest_psi(
    db: np.ndarray, reference: BackscatterHistogram, chip_path: ChipPathConfig
) -> float | None:
    channel_psi = input_drift(reference, scene_histogram(db, chip_path, reference))
    return max(channel_psi.values()) if channel_psi else None


def report(measured: list[ChipPsi], quantile: float) -> None:
    psi = [chip.psi for chip in measured]
    shifted = [chip.shifted_psi for chip in measured]
    for name, values in (("held-out", psi), ("shifted", shifted)):
        percentiles = np.percentile(values, PERCENTILES)
        summary = ", ".join(f"p{p} {v:.3f}" for p, v in zip(PERCENTILES, percentiles, strict=True))
        print(f"{name} PSI over {len(values)} Chips: {summary}")
    for split in sorted({chip.split for chip in measured}):
        split_psi = [chip.psi for chip in measured if chip.split == split]
        print(f"  {split}: {len(split_psi)} Chips, median {np.median(split_psi):.3f}")
    above = np.mean(np.asarray(psi) > STARTING_THRESHOLD)
    print(f"Held-out Chips above the starting {STARTING_THRESHOLD}: {above:.1%}")
    calibration = calibrate_psi_threshold(psi, shifted, quantile)
    print(
        f"Calibrated threshold (q{quantile}): {calibration.threshold:.3f}, "
        f"false warn rate {calibration.false_warn_rate:.1%}, "
        f"detection rate at the shift {calibration.detection_rate:.1%}"
    )
    print(f"Highest {SHOWN_HIGHEST} held-out Chips:")
    for chip in sorted(measured, key=lambda chip: chip.psi, reverse=True)[:SHOWN_HIGHEST]:
        print(f"  {chip.chip_id} ({chip.split}): {chip.psi:.3f}, shifted {chip.shifted_psi:.3f}")


if __name__ == "__main__":
    main()
