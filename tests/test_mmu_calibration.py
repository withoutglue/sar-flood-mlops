"""Minimum mapping unit calibration: flood IoU and area bias per candidate, and the choice."""

import math

import numpy as np
import pytest

from sarflood.flood_extent import FloodExtentConfig
from sarflood.infer import ChampionLineage
from sarflood.mmu_calibration import (
    CalibrationMetrics,
    CandidateMetrics,
    ChipFloodLabels,
    candidate_metrics,
    choose_mmu,
    flood_calibration_record,
)

W, D, N = 1, 0, 255  # Water mask: water, dry, no data
LW, LD, LX = 1, 0, -1  # LabelHand: water, dry, not labelled


def chip(split: str, water_mask, label, permanent=None) -> ChipFloodLabels:
    water_mask = np.array(water_mask, dtype=np.uint8)
    label = np.array(label, dtype=np.int16)
    if permanent is None:
        permanent = np.zeros(water_mask.shape, dtype=bool)
    return ChipFloodLabels(split, water_mask, label, np.array(permanent, dtype=bool))


# A 3x3 flood block (rows 0-2, cols 0-2) the label agrees with, and one speckle pixel at
# (4, 5) the label calls dry.
SPECKLED = chip(
    "val",
    water_mask=[
        [W, W, W, D, D, D],
        [W, W, W, D, D, D],
        [W, W, W, D, D, D],
        [D, D, D, D, D, D],
        [D, D, D, D, D, W],
    ],
    label=[
        [LW, LW, LW, LD, LD, LD],
        [LW, LW, LW, LD, LD, LD],
        [LW, LW, LW, LD, LD, LD],
        [LD, LD, LD, LD, LD, LD],
        [LD, LD, LD, LD, LD, LD],
    ],
)


class TestCandidateMetrics:
    def test_a_unit_above_the_speckle_removes_it_and_one_above_the_flood_removes_all(self):
        by_mmu = {
            m.min_mapping_unit_px: m for m in candidate_metrics([SPECKLED], [1, 2, 10]).candidates
        }
        # MMU 1 keeps the speckle: intersection 9, union 10, predicted 10 of 9 reference.
        assert by_mmu[1].val_iou == 0.9 and math.isclose(by_mmu[1].val_area_bias, 10 / 9)
        # MMU 2 drops the one-pixel speckle and keeps the 9-pixel block.
        assert (by_mmu[2].val_iou, by_mmu[2].val_area_bias) == (1.0, 1.0)
        # MMU 10 drops the block too: nothing predicted.
        assert (by_mmu[10].val_iou, by_mmu[10].val_area_bias) == (0.0, 0.0)

    def test_permanent_water_is_flood_in_neither_and_unlabelled_pixels_do_not_count(self):
        labels = chip(
            "val",
            water_mask=[[W, W, W, W]],
            label=[[LW, LW, LD, LX]],
            permanent=[[True, False, False, False]],
        )
        # (0,0) is Permanent water; (0,3) is not labelled. Left: (0,1) hit, (0,2) false alarm.
        (metrics,) = candidate_metrics([labels], [1]).candidates
        assert (metrics.val_iou, metrics.val_area_bias) == (0.5, 2.0)

    def test_pixels_the_prediction_has_no_data_for_do_not_count(self):
        # (0,1) has no backscatter: labelled water there is not a miss, as in production.
        labels = chip("val", water_mask=[[W, N, D]], label=[[LW, LW, LD]])
        (metrics,) = candidate_metrics([labels], [1]).candidates
        assert (metrics.val_iou, metrics.val_area_bias) == (1.0, 1.0)

    def test_the_region_size_counts_unlabelled_pixels_as_production_does(self):
        # A 3-pixel region, 2 of them unlabelled: an MMU of 3 keeps it, as on a Scene.
        labels = chip("val", water_mask=[[W, W, W, D]], label=[[LW, LX, LX, LD]])
        (metrics,) = candidate_metrics([labels], [3]).candidates
        assert metrics.val_iou == 1.0

    def test_counts_are_pooled_over_chips_and_kept_apart_per_split(self):
        big_hit = chip("val", water_mask=[[W, W, W, W]], label=[[LW, LW, LW, LW]])
        small_miss = chip("val", water_mask=[[D, D, D, D]], label=[[LW, LD, LD, LD]])
        test_alarm = chip("test", water_mask=[[W, D]], label=[[LD, LD]])
        (metrics,) = candidate_metrics([big_hit, small_miss, test_alarm], [1]).candidates
        # Pooled: 4 / 5, not the mean of the Chip IoUs (1.0 and 0.0).
        assert (metrics.val_iou, metrics.val_area_bias) == (0.8, 0.8)
        # Test split: 1 false alarm, no reference flood, so area bias is undefined.
        assert metrics.test_iou == 0.0 and math.isnan(metrics.test_area_bias)

    def test_the_chips_measured_are_counted_per_split(self):
        test_chip = ChipFloodLabels("test", SPECKLED.water_mask, SPECKLED.label, SPECKLED.permanent)
        result = candidate_metrics([SPECKLED, SPECKLED, test_chip], [1, 5])
        assert result.chips_per_split == {"val": 2, "test": 1}

    def test_a_split_without_chips_has_undefined_metrics(self):
        (metrics,) = candidate_metrics([SPECKLED], [1]).candidates
        assert math.isnan(metrics.test_iou) and math.isnan(metrics.test_area_bias)


def metrics(mmu: int, val_iou: float) -> CandidateMetrics:
    nan = float("nan")
    return CandidateMetrics(mmu, val_iou, nan, test_iou=0.99, test_area_bias=nan)


class TestChooseMmu:
    def test_the_highest_val_iou_wins_whatever_the_test_split_says(self):
        assert choose_mmu([metrics(1, 0.5), metrics(10, 0.7), metrics(50, 0.6)]) == 10

    def test_on_a_tie_the_smaller_unit_wins(self):
        assert choose_mmu([metrics(50, 0.7), metrics(10, 0.7), metrics(1, 0.5)]) == 10

    def test_undefined_iou_is_never_chosen(self):
        assert choose_mmu([metrics(1, float("nan")), metrics(5, 0.1)]) == 5

    def test_no_defined_iou_is_an_error(self):
        with pytest.raises(ValueError, match="no val flood"):
            choose_mmu([metrics(1, float("nan"))])


class TestFloodCalibrationRecord:
    def test_row_has_the_chosen_unit_every_candidate_settings_and_lineage(self):
        lineage = ChampionLineage("workspace.sarflood_dev.water_mask", "1", "a431b72e")
        config = FloodExtentConfig(min_occurrence=50, min_mapping_unit_px=50)
        nan = float("nan")
        candidates = [
            CandidateMetrics(1, 0.5, 1.4, 0.45, 1.5),
            CandidateMetrics(10, 0.6, 1.1, 0.55, nan),
        ]
        calibration = CalibrationMetrics(candidates, {"val": 89, "test": 90})
        record = flood_calibration_record(lineage, config, calibration)
        assert (record.model_name, record.model_version, record.dataset_version) == (
            "workspace.sarflood_dev.water_mask",
            "1",
            "a431b72e",
        )
        assert record.min_mapping_unit_px == 10
        assert record.candidate_mmu_px == [1, 10]
        assert (record.val_iou, record.val_area_bias) == ([0.5, 0.6], [1.4, 1.1])
        assert record.test_iou == [0.45, 0.55] and math.isnan(record.test_area_bias[1])
        assert (record.n_val_chips, record.n_test_chips) == (89, 90)
        assert (record.permanent_water_source, record.min_occurrence) == ("gsw-1.4-2021", 50)
