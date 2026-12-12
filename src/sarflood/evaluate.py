"""Water mask metrics and per-Chip scores. Pixels labelled -1 (not labelled or no data) are
ignored.

A Chip's score pools the confusion counts of all its Patches, so a Chip counts once however
many Patches it has. Per-Chip scores are what the Evaluation gate resamples.
"""

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np

from sarflood.preprocess.chips import LABEL_NO_DATA, LABEL_WATER


@dataclass(frozen=True)
class ConfusionCounts:
    """Pixel counts for the water class. Add them to pool Patches or Chips."""

    tp: int
    fp: int
    fn: int
    tn: int

    @classmethod
    def of(cls, prediction: np.ndarray, label: np.ndarray) -> "ConfusionCounts":
        if prediction.shape != label.shape:
            raise ValueError(f"prediction shape {prediction.shape} != label shape {label.shape}")
        labelled = label != LABEL_NO_DATA
        predicted = (prediction == LABEL_WATER)[labelled]
        actual = (label == LABEL_WATER)[labelled]
        return cls(
            tp=int((predicted & actual).sum()),
            fp=int((predicted & ~actual).sum()),
            fn=int((~predicted & actual).sum()),
            tn=int((~predicted & ~actual).sum()),
        )

    def __add__(self, other: "ConfusionCounts") -> "ConfusionCounts":
        return ConfusionCounts(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn
        )

    @property
    def iou(self) -> float:
        return _ratio(self.tp, self.tp + self.fp + self.fn)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    def metrics(self) -> dict[str, float]:
        return {"iou": self.iou, "f1": self.f1, "precision": self.precision, "recall": self.recall}


def ignore_pixels_without_backscatter(label: np.ndarray, db: np.ndarray) -> np.ndarray:
    """The (rows, cols) label with -1 wherever any channel of the (2, rows, cols) dB array has
    no data: the rule `cut_patches` applies, so whole-Chip scores match Patch scores."""
    has_backscatter = np.isfinite(db).all(axis=0)
    return np.where(has_backscatter, label, LABEL_NO_DATA).astype(np.int16)


@dataclass(frozen=True)
class PatchPrediction:
    chip_id: str
    split: str
    prediction: np.ndarray  # (rows, cols) Water mask, 1 = water
    label: np.ndarray  # (rows, cols) int16, -1 = ignore


@dataclass(frozen=True)
class ChipScore:
    chip_id: str
    split: str
    counts: ConfusionCounts

    def row(self) -> dict:
        return {
            "chip_id": self.chip_id,
            "split": self.split,
            **asdict(self.counts),
            **self.counts.metrics(),
        }


def score_chips(patches: Iterable[PatchPrediction]) -> list[ChipScore]:
    """Pool Patch counts per Chip, in the order Chips are first seen. Keeps no pixels."""
    pooled: dict[tuple[str, str], ConfusionCounts] = {}
    for patch in patches:
        key = (patch.chip_id, patch.split)
        counts = ConfusionCounts.of(patch.prediction, patch.label)
        pooled[key] = pooled[key] + counts if key in pooled else counts
    return [ChipScore(chip_id, split, counts) for (chip_id, split), counts in pooled.items()]


def split_metrics(scores: Iterable[ChipScore]) -> dict[str, dict[str, float]]:
    """Per split: metrics on pooled pixels, mean IoU over Chips that have water, Chip count."""
    by_split: dict[str, list[ChipScore]] = {}
    for score in scores:
        by_split.setdefault(score.split, []).append(score)
    return {split: _summary(chip_scores) for split, chip_scores in by_split.items()}


def _summary(scores: list[ChipScore]) -> dict[str, float]:
    pooled = sum((s.counts for s in scores), ConfusionCounts(0, 0, 0, 0))
    chip_ious = [s.counts.iou for s in scores if not math.isnan(s.counts.iou)]
    return {
        **pooled.metrics(),
        "mean_chip_iou": float(np.mean(chip_ious)) if chip_ious else float("nan"),
        "n_chips": len(scores),
    }


def _ratio(numerator: int, denominator: int) -> float:
    """NaN when undefined (no water in label or prediction), so averages can skip it."""
    return numerator / denominator if denominator else float("nan")
