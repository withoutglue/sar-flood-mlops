"""Drift monitoring: PSI per channel against the Drift reference, and water fraction bounds."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from sarflood.drift_reference import BackscatterHistogram
from sarflood.infer import ScenePredictionRecord
from sarflood.monitor import (
    MonitoringConfig,
    calibrate_psi_threshold,
    drift_record,
    input_drift,
    load_monitoring_config,
    pooled_psi,
    psi,
    sample_drift_windows,
    scene_histogram,
)
from sarflood.preprocess.chips import ChipPathConfig

CHIP_PATH = ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))

PSI_WARN = 0.2


def gaussian_counts(center: float, n_bins: int = 100, n: int = 100_000) -> np.ndarray:
    values = np.random.default_rng(0).normal(center, 0.1, n).clip(0, 1)
    counts, _ = np.histogram(values, bins=np.linspace(0, 1, n_bins + 1))
    return counts


class TestPsi:
    def test_identical_histograms_give_zero(self):
        counts = gaussian_counts(0.5)
        assert psi(counts, counts) == 0.0

    def test_same_shape_at_a_different_total_gives_zero(self):
        counts = gaussian_counts(0.5)
        assert psi(counts, 3 * counts) == 0.0

    def test_a_shifted_histogram_is_above_the_warn_threshold(self):
        assert psi(gaussian_counts(0.5), gaussian_counts(0.6)) > PSI_WARN

    def test_a_small_shift_stays_below_the_warn_threshold(self):
        assert psi(gaussian_counts(0.5), gaussian_counts(0.51)) < PSI_WARN

    def test_bins_empty_on_one_side_give_a_finite_value(self):
        reference = np.array([100, 0, 0])
        scene = np.array([0, 0, 100])
        assert np.isfinite(psi(reference, scene)) and psi(reference, scene) > PSI_WARN


class TestSceneHistogram:
    def test_counts_chip_path_values_not_db(self):
        db = np.stack([np.full((4, 4), -12.5), np.full((4, 4), -17.5)]).astype(np.float32)
        histogram = scene_histogram(db, CHIP_PATH, BackscatterHistogram.empty(n_bins=4))
        # -12.5 dB is 0.5 of the VV clip range and -17.5 dB is 0.5 of the VH one: bin 2 of 4
        np.testing.assert_array_equal(histogram.counts, [[0, 0, 16, 0], [0, 0, 16, 0]])

    def test_pixels_without_data_in_any_channel_are_not_counted(self):
        db = np.full((2, 3, 3), -10.0, dtype=np.float32)
        db[0, 0, 0] = np.nan
        db[1, 2, 2] = np.nan
        histogram = scene_histogram(db, CHIP_PATH, BackscatterHistogram.empty(n_bins=4))
        np.testing.assert_array_equal(histogram.counts.sum(axis=1), [7, 7])

    def test_uses_the_bins_of_the_reference(self):
        reference = BackscatterHistogram.empty(n_bins=7)
        db = np.full((2, 2, 2), -10.0, dtype=np.float32)
        histogram = scene_histogram(db, CHIP_PATH, reference)
        np.testing.assert_array_equal(histogram.bin_edges, reference.bin_edges)


def histogram(vv_center: float, vh_center: float) -> BackscatterHistogram:
    return BackscatterHistogram(
        bin_edges=np.linspace(0, 1, 101),
        counts=np.stack([gaussian_counts(vv_center), gaussian_counts(vh_center)]),
    )


class TestInputDrift:
    def test_gives_psi_per_channel(self):
        drift = input_drift(histogram(0.5, 0.5), histogram(0.5, 0.6))
        assert drift["vv"] == 0.0 and drift["vh"] > PSI_WARN

    def test_is_none_when_the_scene_has_no_valid_pixels(self):
        assert input_drift(histogram(0.5, 0.5), BackscatterHistogram.empty()) is None

    def test_rejects_histograms_on_different_bins(self):
        with pytest.raises(ValueError, match="bins"):
            input_drift(histogram(0.5, 0.5), BackscatterHistogram.empty(n_bins=10))


CONFIG = MonitoringConfig(
    psi_warn_threshold=PSI_WARN, water_fraction_min=0.001, water_fraction_max=0.5
)
PREDICTION = ScenePredictionRecord(
    scene_id="Bolivia_103757_S1Hand",
    scene_path="/Volumes/workspace/sarflood_dev/landing/Bolivia_103757_S1Hand.tif",
    water_mask_path="/Volumes/workspace/sarflood_dev/predictions/water_mask/v1/x.tif",
    rows=512,
    cols=512,
    valid_fraction=0.388,
    water_fraction=0.2,
    model_name="workspace.sarflood_dev.water_mask",
    model_version="1",
    dataset_version="a431b72e",
    processing_chain_version="sen1floods11-gee",
    predicted_at=datetime(2026, 12, 10, 6, 0, tzinfo=UTC),
)


class TestDriftRecord:
    def test_carries_the_lineage_of_the_scene_prediction(self):
        record = drift_record(PREDICTION, {"vv": 0.01, "vh": 0.02}, CONFIG)
        assert (
            record.scene_id,
            record.model_name,
            record.model_version,
            record.dataset_version,
            record.processing_chain_version,
            record.predicted_at,
        ) == (
            "Bolivia_103757_S1Hand",
            "workspace.sarflood_dev.water_mask",
            "1",
            "a431b72e",
            "sen1floods11-gee",
            datetime(2026, 12, 10, 6, 0, tzinfo=UTC),
        )

    def test_no_warning_below_the_thresholds(self):
        record = drift_record(PREDICTION, {"vv": 0.01, "vh": 0.2}, CONFIG)
        assert (record.psi_vv, record.psi_vh) == (0.01, 0.2)
        assert not record.input_drift_warn and not record.prediction_drift_warn

    def test_psi_above_the_threshold_in_one_channel_warns(self):
        record = drift_record(PREDICTION, {"vv": 0.01, "vh": 0.21}, CONFIG)
        assert record.input_drift_warn

    @pytest.mark.parametrize("water_fraction", [0.0005, 0.6])
    def test_water_fraction_outside_the_bounds_warns(self, water_fraction):
        prediction = replace(PREDICTION, water_fraction=water_fraction)
        record = drift_record(prediction, {"vv": 0.0, "vh": 0.0}, CONFIG)
        assert record.water_fraction == water_fraction and record.prediction_drift_warn

    def test_records_the_thresholds_it_was_checked_against(self):
        record = drift_record(PREDICTION, {"vv": 0.0, "vh": 0.0}, CONFIG)
        assert (
            record.psi_warn_threshold,
            record.water_fraction_min,
            record.water_fraction_max,
        ) == (
            0.2,
            0.001,
            0.5,
        )

    def test_a_scene_without_valid_pixels_has_no_drift_values_and_no_warning(self):
        prediction = replace(PREDICTION, water_fraction=None)
        record = drift_record(prediction, None, CONFIG)
        assert (record.psi_vv, record.psi_vh, record.water_fraction) == (None, None, None)
        assert not record.input_drift_warn and not record.prediction_drift_warn


REPO_CONFIG = Path(__file__).parents[1] / "configs" / "monitoring.yaml"


class TestMonitoringConfig:
    def test_repo_config_warns_above_psi_0_2(self):
        assert load_monitoring_config(REPO_CONFIG).psi_warn_threshold == 0.2

    def test_loads_water_fraction_bounds(self, tmp_path):
        path = tmp_path / "monitoring.yaml"
        path.write_text(
            "input_drift:\n  psi_warn_threshold: 0.3\n"
            "prediction_drift:\n  water_fraction_min: 0.01\n  water_fraction_max: 0.4\n"
        )
        assert load_monitoring_config(path) == MonitoringConfig(
            psi_warn_threshold=0.3, water_fraction_min=0.01, water_fraction_max=0.4
        )

    @pytest.mark.parametrize(
        "psi_warn_threshold, water_min, water_max",
        [(0.0, 0.0, 0.5), (0.2, 0.5, 0.5), (0.2, -0.1, 0.5), (0.2, 0.0, 1.1)],
    )
    def test_rejects_thresholds_that_cannot_work(self, psi_warn_threshold, water_min, water_max):
        with pytest.raises(ValueError):
            MonitoringConfig(psi_warn_threshold, water_min, water_max)


class TestCalibratePsiThreshold:
    HELD_OUT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    def test_threshold_is_the_quantile_of_held_out_chip_psi(self):
        calibration = calibrate_psi_threshold(self.HELD_OUT, [2.0] * 10, quantile=0.9)
        assert calibration.threshold == 0.9

    def test_held_out_chips_above_the_threshold_are_the_false_warn_rate(self):
        calibration = calibrate_psi_threshold(self.HELD_OUT, [2.0] * 10, quantile=0.9)
        assert calibration.false_warn_rate == 0.1

    def test_shifted_chips_above_the_threshold_are_the_detection_rate(self):
        shifted = [0.5, 0.95, 1.5, 2.0]
        calibration = calibrate_psi_threshold(self.HELD_OUT, shifted, quantile=0.9)
        assert calibration.detection_rate == 0.75

    def test_rejects_an_empty_held_out_set(self):
        with pytest.raises(ValueError, match="held-out"):
            calibrate_psi_threshold([], [1.0], quantile=0.95)


def two_bin_histogram(vv: list[int], vh: list[int]) -> BackscatterHistogram:
    return BackscatterHistogram(bin_edges=np.array([0.0, 0.5, 1.0]), counts=np.array([vv, vh]))


class TestPooledPsi:
    REFERENCE = two_bin_histogram([10, 10], [10, 10])

    def test_scenes_that_differ_in_opposite_ways_pool_to_no_drift(self):
        dark = two_bin_histogram([10, 0], [10, 0])
        bright = two_bin_histogram([0, 10], [0, 10])
        assert pooled_psi(self.REFERENCE, [dark]) > PSI_WARN
        assert pooled_psi(self.REFERENCE, [dark, bright]) == 0.0

    def test_is_the_highest_channel_psi(self):
        scene = two_bin_histogram([10, 10], [10, 0])
        assert pooled_psi(self.REFERENCE, [scene]) == psi(np.array([10, 10]), np.array([10, 0]))


class TestSampleDriftWindows:
    def test_gives_the_asked_number_of_windows_of_distinct_scenes(self):
        windows = sample_drift_windows(n_scenes=20, window_size=5, n_windows=50, seed=0)
        assert len(windows) == 50
        assert all(len(set(window)) == 5 and set(window) <= set(range(20)) for window in windows)

    def test_is_repeatable_with_a_seed(self):
        first = sample_drift_windows(n_scenes=20, window_size=5, n_windows=3, seed=7)
        second = sample_drift_windows(n_scenes=20, window_size=5, n_windows=3, seed=7)
        assert first == second

    def test_rejects_a_window_larger_than_the_scenes(self):
        with pytest.raises(ValueError, match="window"):
            sample_drift_windows(n_scenes=3, window_size=5, n_windows=1, seed=0)
