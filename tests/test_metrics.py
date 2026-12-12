import math

import numpy as np
import pytest

from sarflood.evaluate import ConfusionCounts, ignore_pixels_without_backscatter

# label: 1 water, 0 dry, -1 ignore. prediction: 1 water, 0 dry.
LABEL = np.array([[1, 1, 1, 0], [0, 0, -1, -1]], dtype=np.int16)
PREDICTION = np.array([[1, 1, 0, 1], [0, 0, 1, 0]], dtype=np.uint8)


class TestConfusionCounts:
    def test_counts_only_labelled_pixels(self):
        counts = ConfusionCounts.of(PREDICTION, LABEL)
        assert counts == ConfusionCounts(tp=2, fp=1, fn=1, tn=2)

    def test_metrics_from_a_worked_example(self):
        counts = ConfusionCounts(tp=2, fp=1, fn=1, tn=2)
        assert counts.iou == pytest.approx(0.5)
        assert counts.precision == pytest.approx(2 / 3)
        assert counts.recall == pytest.approx(2 / 3)
        assert counts.f1 == pytest.approx(2 / 3)

    def test_adding_counts_pools_them(self):
        total = ConfusionCounts(1, 2, 3, 4) + ConfusionCounts(10, 20, 30, 40)
        assert total == ConfusionCounts(11, 22, 33, 44)

    def test_metrics_are_nan_when_undefined(self):
        all_dry = ConfusionCounts(tp=0, fp=0, fn=0, tn=5)
        assert math.isnan(all_dry.iou)
        assert math.isnan(all_dry.precision)
        assert math.isnan(all_dry.recall)
        assert math.isnan(all_dry.f1)

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape"):
            ConfusionCounts.of(PREDICTION, LABEL[:, :2])


class TestIgnorePixelsWithoutBackscatter:
    def test_labelled_pixels_without_backscatter_become_ignored(self):
        label = np.array([[1, 0], [1, -1]], dtype=np.int16)
        db = np.full((2, 2, 2), -15.0, dtype=np.float32)
        db[0, 0, 0] = np.nan  # VV missing on a water pixel
        db[1, 1, 0] = np.nan  # VH missing on a water pixel
        expected = np.array([[-1, 0], [-1, -1]], dtype=np.int16)
        np.testing.assert_array_equal(ignore_pixels_without_backscatter(label, db), expected)
