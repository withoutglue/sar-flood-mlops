"""Bundle job: choose the Drift window size and its PSI warn threshold from held-out Chips.

    calibrate_psi.py CATALOG SCHEMA MODEL_NAME [--quantile 0.95] [--offset-db 4.0]
                     [--window-sizes 1 2 5 10 20] [--windows 1000]

Every Chip of the Champion's Dataset version outside the train split (val, Test split,
Bolivia set, Label stream) goes through the same steps as a Scene in `monitor_drift`, once
as it is and once with `offset_db` added. For each window size N, random Drift windows of N
Chips are pooled and compared with the Drift reference (ADR 0002). The threshold is the
`quantile` of the unshifted windows; the detection rate is the share of the same windows,
shifted, above it.

Windows are sampled twice: mixed across Events, and from a single Event, as when one
Activation's Products are predicted one after another. Single-Event windows show the false
warn rate the mixed threshold would have in that case, and their own threshold.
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
from sarflood.monitor import (
    PsiCalibration,
    calibrate_psi_threshold,
    pooled_psi,
    sample_drift_windows,
    sample_event_windows,
    scene_histogram,
)
from sarflood.preprocess.chips import ChipPathConfig
from sarflood.registry import champion_lineage, drift_inputs
from sarflood.scene import SceneContractError, read_scene
from sarflood.storage import UcSchema

CHIPS_TABLE = "chips"
SEED = 0


@dataclass(frozen=True)
class ChipHistograms:
    chip_id: str
    split: str
    event: str
    histogram: BackscatterHistogram
    shifted: BackscatterHistogram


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
        f"{len(chips)} held-out Chip(s), shift +{args.offset_db} dB, q{args.quantile}, "
        f"{args.windows} windows per size"
    )
    measured = [
        result
        for chip in chips
        if (result := chip_histograms(chip, chip_path, reference, args.offset_db)) is not None
    ]
    if not measured:
        raise RuntimeError("no held-out Chip could be measured; see the SKIPPED lines above")
    report_per_split(reference, measured)
    events = [chip.event for chip in measured]
    for window_size in args.window_sizes:
        mixed_windows = sample_drift_windows(len(measured), window_size, args.windows, SEED)
        mixed = calibrate_windows(reference, measured, mixed_windows, args.quantile)
        print(f"N={window_size:>3} mixed:        {describe(mixed)}")
        try:
            event_windows = sample_event_windows(events, window_size, args.windows, SEED)
        except ValueError as error:
            print(f"N={window_size:>3} single-Event: {error}")
            continue
        single = calibrate_windows(reference, measured, event_windows, args.quantile)
        at_mixed = share_above(window_psi(reference, measured, event_windows), mixed.threshold)
        print(
            f"N={window_size:>3} single-Event: {describe(single)}, "
            f"false warn at the mixed threshold {at_mixed:.1%}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--offset-db", type=float, default=4.0)
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    parser.add_argument("--windows", type=int, default=1000, help="sampled per window size")
    return parser.parse_args()


def held_out_chips(spark: SparkSession, uc_schema: UcSchema, dataset_version: str) -> list[Row]:
    """Chip GeoTIFFs with a held-out split. `patches.s1_path` is the Patch array, not the Chip."""
    patches = uc_schema.table_full_name(PATCHES.name)
    chips = uc_schema.table_full_name(CHIPS_TABLE)
    query = (
        f"SELECT DISTINCT p.chip_id, p.split, p.event, c.s1_path FROM {patches} p "
        f"JOIN {chips} c USING (chip_id) "
        "WHERE p.dataset_version = :dataset_version AND p.split != :train ORDER BY p.chip_id"
    )
    params = {"dataset_version": dataset_version, "train": PatchSplit.TRAIN.value}
    return spark.sql(query, args=params).collect()


def chip_histograms(
    chip: Row, chip_path: ChipPathConfig, reference: BackscatterHistogram, offset_db: float
) -> ChipHistograms | None:
    """The Chip's histograms as it is and shifted; None if it is not a valid Scene."""
    try:
        db = read_scene(Path(chip.s1_path)).read()  # a Chip: 512 × 512
    except SceneContractError as error:
        print(f"SKIPPED {error}")
        return None
    histogram = scene_histogram([db], chip_path, reference)
    if histogram.counts.sum() == 0:
        print(f"SKIPPED {chip.chip_id}: no valid pixel")
        return None
    shifted = scene_histogram([db + np.float32(offset_db)], chip_path, reference)
    return ChipHistograms(chip.chip_id, chip.split, chip.event, histogram, shifted)


def report_per_split(reference: BackscatterHistogram, measured: list[ChipHistograms]) -> None:
    for split in sorted({chip.split for chip in measured}):
        psi = [pooled_psi(reference, [c.histogram]) for c in measured if c.split == split]
        print(f"  {split}: {len(psi)} Chips, median single-Chip PSI {np.median(psi):.3f}")


def calibrate_windows(
    reference: BackscatterHistogram,
    measured: list[ChipHistograms],
    windows: list[list[int]],
    quantile: float,
) -> PsiCalibration:
    """Threshold and rates for these Drift windows of Chips, shifted and not."""
    held_out = window_psi(reference, measured, windows)
    shifted = window_psi(reference, measured, windows, shifted=True)
    return calibrate_psi_threshold(held_out, shifted, quantile)


def window_psi(
    reference: BackscatterHistogram,
    measured: list[ChipHistograms],
    windows: list[list[int]],
    shifted: bool = False,
) -> list[float]:
    def histogram(chip: ChipHistograms) -> BackscatterHistogram:
        return chip.shifted if shifted else chip.histogram

    return [pooled_psi(reference, [histogram(measured[i]) for i in w]) for w in windows]


def share_above(values: list[float], threshold: float) -> float:
    return float(np.mean(np.asarray(values) > threshold))


def describe(calibration: PsiCalibration) -> str:
    return (
        f"threshold {calibration.threshold:.3f}, "
        f"false warn {calibration.false_warn_rate:.1%}, "
        f"detection {calibration.detection_rate:.1%}"
    )


if __name__ == "__main__":
    main()
