import numpy as np
import pytest

from sarflood.drift_reference import BackscatterHistogram, valid_patch_pixels
from sarflood.models.baseline import OtsuBaseline, otsu_threshold


def image(vv: list[float], vh: list[float]) -> np.ndarray:
    """A (2, 1, n) Chip-path image: one row of scaled pixels per channel."""
    return np.array([[vv], [vh]], dtype=np.float32)


def bimodal_vh_histogram(low: float = 0.2, high: float = 0.7) -> BackscatterHistogram:
    """VH modes at `low` (water, 1 part) and `high` (land, 3 parts), with a gap between."""
    rng = np.random.default_rng(0)
    vh = np.concatenate([rng.normal(low, 0.03, 2000), rng.normal(high, 0.03, 6000)])
    vh = np.clip(vh, 0, 1).astype(np.float32)
    pixels = np.stack([np.full_like(vh, 0.5), vh])[:, None, :]
    histogram = BackscatterHistogram.empty(n_bins=100)
    histogram.add(pixels, np.ones(pixels.shape[1:], dtype=bool))
    return histogram


class TestBackscatterHistogram:
    def test_counts_each_channel_into_fixed_bins(self):
        histogram = BackscatterHistogram.empty(n_bins=4)
        histogram.add(image([0.1, 0.6, 1.0], [0.3, 0.3, 0.9]), np.ones((1, 3), dtype=bool))
        assert histogram.counts.tolist() == [[1, 0, 1, 1], [0, 2, 0, 1]]

    def test_skips_invalid_pixels_and_accumulates(self):
        histogram = BackscatterHistogram.empty(n_bins=2)
        valid = np.array([[True, False]])
        histogram.add(image([0.1, 0.9], [0.1, 0.9]), valid)
        histogram.add(image([0.9, 0.9], [0.9, 0.9]), valid)
        assert histogram.counts.tolist() == [[1, 1], [1, 1]]

    def test_round_trips_through_a_dict(self):
        histogram = BackscatterHistogram.empty(n_bins=3)
        histogram.add(image([0.2], [0.8]), np.ones((1, 1), dtype=bool))
        restored = BackscatterHistogram.from_dict(histogram.to_dict())
        np.testing.assert_array_equal(restored.counts, histogram.counts)
        np.testing.assert_array_equal(restored.bin_edges, histogram.bin_edges)


class TestValidPatchPixels:
    def test_no_data_pixel_is_unlabelled_and_zero_in_both_channels(self):
        patch_image = image([0.0, 0.0, 0.0, 0.4], [0.0, 0.3, 0.0, 0.0])
        label = np.array([[-1, -1, 0, -1]], dtype=np.int16)
        assert valid_patch_pixels(patch_image, label).tolist() == [[False, True, True, True]]


class TestOtsuThreshold:
    def test_splits_two_separated_modes(self):
        counts = np.array([4, 0, 0, 0, 4])
        threshold = otsu_threshold(counts, np.arange(6, dtype=float))
        assert 1 <= threshold <= 4

    def test_lies_between_the_modes_of_a_bimodal_histogram(self):
        histogram = bimodal_vh_histogram()
        threshold = otsu_threshold(histogram.counts[1], histogram.bin_edges)
        assert 0.25 < threshold < 0.65

    def test_rejects_an_empty_histogram(self):
        with pytest.raises(ValueError, match="empty"):
            otsu_threshold(np.zeros(3, dtype=int), np.arange(4, dtype=float))


class TestOtsuBaseline:
    def test_fit_takes_the_threshold_from_the_vh_histogram(self):
        assert 0.25 < OtsuBaseline.fit(bimodal_vh_histogram()).vh_threshold < 0.65

    def test_marks_pixels_below_the_vh_threshold_as_water(self):
        baseline = OtsuBaseline(vh_threshold=0.5)
        batch = image([0.9, 0.1, 0.1], [0.2, 0.5, 0.8])[None]
        assert baseline.predict_water(batch).tolist() == [[[True, False, False]]]
