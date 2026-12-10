import numpy as np
import pytest

from sarflood.preprocess.chips import ChipPathConfig, apply_chip_path

CONFIG = ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))


def backscatter(vv: list[float], vh: list[float]) -> np.ndarray:
    """A (2, 1, n) sigma0-dB array: one row of pixels per channel."""
    return np.array([[vv], [vh]], dtype=np.float32)


class TestScaling:
    def test_maps_each_channel_range_onto_unit_interval(self):
        image, _ = apply_chip_path(backscatter([-25.0, -12.5, 0.0], [-30.0, -17.5, -5.0]), CONFIG)
        np.testing.assert_allclose(image[0, 0], [0.0, 0.5, 1.0])
        np.testing.assert_allclose(image[1, 0], [0.0, 0.5, 1.0])

    def test_clips_values_outside_the_channel_range(self):
        image, _ = apply_chip_path(backscatter([-40.0, 3.0], [-45.0, 0.0]), CONFIG)
        np.testing.assert_allclose(image[:, 0], [[0.0, 1.0], [0.0, 1.0]])

    def test_takes_db_as_is_without_log10(self):
        image, _ = apply_chip_path(backscatter([-20.0], [-10.0]), CONFIG)
        np.testing.assert_allclose(image[:, 0, 0], [0.2, 0.8], rtol=1e-6)

    def test_returns_float32(self):
        image, _ = apply_chip_path(backscatter([-10.0], [-10.0]), CONFIG)
        assert image.dtype == np.float32


class TestNoDataMasking:
    def test_marks_a_pixel_invalid_when_any_channel_is_not_finite(self):
        _, valid = apply_chip_path(
            backscatter([np.nan, -10.0, -10.0], [-10.0, np.inf, -10.0]), CONFIG
        )
        assert valid[0].tolist() == [False, False, True]

    def test_sets_invalid_pixels_to_zero_in_every_channel(self):
        image, _ = apply_chip_path(backscatter([np.nan], [-10.0]), CONFIG)
        assert image[:, 0, 0].tolist() == [0.0, 0.0]
        assert np.isfinite(image).all()


class TestConfig:
    def test_rejects_a_range_whose_minimum_is_not_below_its_maximum(self):
        with pytest.raises(ValueError, match="vh_clip_db"):
            ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-5.0, -5.0))

    def test_rejects_input_without_two_channels(self):
        with pytest.raises(ValueError, match="2 channels"):
            apply_chip_path(np.zeros((1, 2, 2), dtype=np.float32), CONFIG)
