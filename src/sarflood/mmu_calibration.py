"""Calibrate the minimum mapping unit (MMU) of the Flood extent for one model version.

Each val and Test split Chip's predicted Water mask becomes a Flood extent under every candidate
MMU and is compared with the hand label's flood: `LabelHand` water minus the same Permanent
water. The reference has no MMU. Pixels labelled -1 and pixels with no data in the Water mask
(no backscatter) are excluded, as production counts only pixels with data. Intersections and unions
are summed over Chips (pooled IoU). The MMU with the highest val IoU is chosen; the Test split
is reported, never used to choose.
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from sarflood.data.patch_tables import AppendOnlyTable
from sarflood.data.splits import PatchSplit
from sarflood.flood_extent import FLOOD, FloodExtentConfig, flood_extent, remove_small_regions
from sarflood.infer import ChampionLineage
from sarflood.ingest.jrc_gsw import GSW_VERSION
from sarflood.models.pyfunc import NO_DATA
from sarflood.preprocess.chips import LABEL_NO_DATA, LABEL_WATER

CALIBRATION_SPLITS = (PatchSplit.VAL, PatchSplit.TEST)  # never the Bolivia set or Label stream


@dataclass(frozen=True)
class ChipFloodLabels:
    """One Chip's predicted Water mask, its hand label and Permanent water, on one grid."""

    split: str
    water_mask: np.ndarray  # (rows, cols) uint8: 1 water, 0 dry, 255 no data
    label: np.ndarray  # (rows, cols) int16 LabelHand: 1 water, 0 dry, -1 not labelled
    permanent: np.ndarray  # (rows, cols) bool


@dataclass(frozen=True)
class FloodOverlap:
    """Counts of predicted and reference flood over the pixels that are labelled and have
    data in the Water mask. Add them to pool Chips."""

    intersection: int
    union: int
    predicted: int
    reference: int

    def __add__(self, other: "FloodOverlap") -> "FloodOverlap":
        return FloodOverlap(
            self.intersection + other.intersection,
            self.union + other.union,
            self.predicted + other.predicted,
            self.reference + other.reference,
        )

    @property
    def iou(self) -> float:
        return _ratio(self.intersection, self.union)

    @property
    def area_bias(self) -> float:
        """Predicted / reference flood pixels: above 1 over-maps, below 1 under-maps."""
        return _ratio(self.predicted, self.reference)


NO_OVERLAP = FloodOverlap(0, 0, 0, 0)


@dataclass(frozen=True)
class CandidateMetrics:
    """Pooled flood IoU and area bias of one candidate MMU; NaN where undefined."""

    min_mapping_unit_px: int
    val_iou: float
    val_area_bias: float
    test_iou: float
    test_area_bias: float


@dataclass(frozen=True)
class CalibrationMetrics:
    candidates: list[CandidateMetrics]  # in candidate order
    chips_per_split: dict[str, int]


def candidate_metrics(
    chips: Iterable[ChipFloodLabels], candidates: Iterable[int]
) -> CalibrationMetrics:
    """Metrics per candidate, and the Chips counted. Keeps counts, not pixels, of each Chip."""
    candidates = list(candidates)
    pooled: dict[tuple[str, int], FloodOverlap] = {}
    chips_per_split: Counter[str] = Counter()
    for labels in chips:
        chips_per_split[labels.split] += 1
        for mmu in candidates:
            key = (labels.split, mmu)
            pooled[key] = pooled.get(key, NO_OVERLAP) + flood_overlap(labels, mmu)
    return CalibrationMetrics([_metrics(mmu, pooled) for mmu in candidates], dict(chips_per_split))


def choose_mmu(metrics: Iterable[CandidateMetrics]) -> int:
    """The MMU with the highest pooled val IoU; on a tie, the smaller one."""
    defined = [m for m in metrics if not math.isnan(m.val_iou)]
    if not defined:
        raise ValueError("no candidate has a defined val IoU: no val flood, predicted or labelled")
    best = max(defined, key=lambda m: (m.val_iou, -m.min_mapping_unit_px))
    return best.min_mapping_unit_px


def flood_overlap(labels: ChipFloodLabels, min_mapping_unit_px: int) -> FloodOverlap:
    flood = flood_extent(labels.water_mask, labels.permanent)
    predicted = remove_small_regions(flood, min_mapping_unit_px) == FLOOD
    reference = (labels.label == LABEL_WATER) & ~labels.permanent
    counted = (labels.label != LABEL_NO_DATA) & (labels.water_mask != NO_DATA)
    predicted, reference = predicted[counted], reference[counted]
    return FloodOverlap(
        intersection=int((predicted & reference).sum()),
        union=int((predicted | reference).sum()),
        predicted=int(predicted.sum()),
        reference=int(reference.sum()),
    )


def _metrics(mmu: int, pooled: dict[tuple[str, int], FloodOverlap]) -> CandidateMetrics:
    val = pooled.get((PatchSplit.VAL, mmu), NO_OVERLAP)
    test = pooled.get((PatchSplit.TEST, mmu), NO_OVERLAP)
    return CandidateMetrics(mmu, val.iou, val.area_bias, test.iou, test.area_bias)


@dataclass(frozen=True)
class FloodCalibrationRecord:
    """One calibration run for one model version. The candidate arrays are parallel: element
    i of each metric belongs to candidate_mmu_px[i]. The latest row per model version wins."""

    model_name: str
    model_version: str
    dataset_version: str
    permanent_water_source: str
    min_occurrence: int
    min_mapping_unit_px: int  # the chosen MMU
    candidate_mmu_px: list[int]
    val_iou: list[float]
    val_area_bias: list[float]
    test_iou: list[float]
    test_area_bias: list[float]
    n_val_chips: int
    n_test_chips: int
    calibrated_at: datetime


FLOOD_CALIBRATIONS = AppendOnlyTable(
    name="flood_calibrations",
    row_type=FloodCalibrationRecord,
    comment="Minimum mapping unit per model version and calibration run; the latest row wins",
    checks={
        "positive_min_mapping_unit": "min_mapping_unit_px >= 1",
        "chosen_is_a_candidate": (
            "array_contains(candidate_mmu_px, CAST(min_mapping_unit_px AS BIGINT))"
        ),
        "one_metric_per_candidate": (
            "size(val_iou) = size(candidate_mmu_px)"
            " AND size(val_area_bias) = size(candidate_mmu_px)"
            " AND size(test_iou) = size(candidate_mmu_px)"
            " AND size(test_area_bias) = size(candidate_mmu_px)"
        ),
    },
)


def flood_calibration_record(
    lineage: ChampionLineage, config: FloodExtentConfig, calibration: CalibrationMetrics
) -> FloodCalibrationRecord:
    """The row for this run, with the MMU `choose_mmu` picks from the candidates."""
    metrics, chips_per_split = calibration.candidates, calibration.chips_per_split
    return FloodCalibrationRecord(
        model_name=lineage.model_name,
        model_version=lineage.model_version,
        dataset_version=lineage.dataset_version,
        permanent_water_source=GSW_VERSION,
        min_occurrence=config.min_occurrence,
        min_mapping_unit_px=choose_mmu(metrics),
        candidate_mmu_px=[m.min_mapping_unit_px for m in metrics],
        val_iou=[m.val_iou for m in metrics],
        val_area_bias=[m.val_area_bias for m in metrics],
        test_iou=[m.test_iou for m in metrics],
        test_area_bias=[m.test_area_bias for m in metrics],
        n_val_chips=chips_per_split.get(PatchSplit.VAL, 0),
        n_test_chips=chips_per_split.get(PatchSplit.TEST, 0),
        calibrated_at=datetime.now(UTC),
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")
