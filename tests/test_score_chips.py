import math

import numpy as np
import pytest

from sarflood.evaluate import (
    ChipScore,
    ConfusionCounts,
    PatchPrediction,
    score_chips,
    split_metrics,
)

WATER = np.ones((2, 2), dtype=np.uint8)
DRY = np.zeros((2, 2), dtype=np.uint8)
WATER_LABEL = np.ones((2, 2), dtype=np.int16)
DRY_LABEL = np.zeros((2, 2), dtype=np.int16)


def patch(chip_id: str, split: str, prediction, label) -> PatchPrediction:
    return PatchPrediction(chip_id=chip_id, split=split, prediction=prediction, label=label)


class TestScoreChips:
    def test_pools_the_patches_of_one_chip(self):
        scores = score_chips(
            [
                patch("A", "val", WATER, WATER_LABEL),  # tp 4
                patch("A", "val", WATER, DRY_LABEL),  # fp 4
            ]
        )
        assert scores == [ChipScore("A", "val", ConfusionCounts(tp=4, fp=4, fn=0, tn=0))]
        assert scores[0].counts.iou == pytest.approx(0.5)

    def test_keeps_chips_apart_in_first_seen_order(self):
        scores = score_chips(
            [
                patch("B", "test", DRY, WATER_LABEL),
                patch("A", "val", WATER, WATER_LABEL),
                patch("B", "test", DRY, DRY_LABEL),
            ]
        )
        assert [(s.chip_id, s.split) for s in scores] == [("B", "test"), ("A", "val")]
        assert scores[0].counts == ConfusionCounts(tp=0, fp=0, fn=4, tn=4)

    def test_accepts_a_generator(self):
        scores = score_chips(patch("A", "val", WATER, WATER_LABEL) for _ in range(3))
        assert scores[0].counts.tp == 12


class TestSplitMetrics:
    def test_pooled_metrics_and_mean_chip_iou_per_split(self):
        scores = [
            ChipScore("A", "val", ConfusionCounts(tp=4, fp=0, fn=0, tn=0)),  # iou 1
            ChipScore("B", "val", ConfusionCounts(tp=1, fp=3, fn=0, tn=0)),  # iou 0.25
            ChipScore("C", "test", ConfusionCounts(tp=1, fp=1, fn=0, tn=0)),  # iou 0.5
        ]
        metrics = split_metrics(scores)
        assert metrics["val"]["iou"] == pytest.approx(5 / 8)
        assert metrics["val"]["mean_chip_iou"] == pytest.approx(0.625)
        assert metrics["val"]["n_chips"] == 2
        assert metrics["test"]["precision"] == pytest.approx(0.5)

    def test_mean_chip_iou_skips_chips_without_water(self):
        scores = [
            ChipScore("A", "val", ConfusionCounts(tp=1, fp=1, fn=0, tn=0)),
            ChipScore("B", "val", ConfusionCounts(tp=0, fp=0, fn=0, tn=9)),
        ]
        metrics = split_metrics(scores)
        assert metrics["val"]["mean_chip_iou"] == pytest.approx(0.5)
        assert metrics["val"]["n_chips"] == 2
        assert not math.isnan(metrics["val"]["iou"])
