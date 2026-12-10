import numpy as np
import pytest

from sarflood.preprocess.chips import LABEL_NO_DATA, ChipPathConfig, ChipRasters, cut_patches

CONFIG = ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))


def chip(size: int = 4) -> ChipRasters:
    """A small all-valid, all-dry Chip; tests overwrite the pixels they care about."""
    return ChipRasters(
        s1_db=np.full((2, size, size), -10.0, dtype=np.float32),
        label=np.zeros((size, size), dtype=np.int16),
        permanent_water=np.zeros((size, size), dtype=np.uint8),
    )


class TestGrid:
    def test_cuts_a_chip_into_non_overlapping_squares(self):
        patches = cut_patches(chip(4), CONFIG, patch_size=2)
        assert [(p.row_off, p.col_off) for p in patches] == [(0, 0), (0, 2), (2, 0), (2, 2)]
        assert all(p.image.shape == (2, 2, 2) and p.label.shape == (2, 2) for p in patches)

    def test_takes_pixels_from_the_patch_window(self):
        rasters = chip(4)
        rasters.label[2, 3] = 1
        bottom_right = cut_patches(rasters, CONFIG, patch_size=2)[3]
        assert bottom_right.label.tolist() == [[0, 1], [0, 0]]

    def test_rejects_a_patch_size_that_does_not_divide_the_chip(self):
        with pytest.raises(ValueError, match="does not divide"):
            cut_patches(chip(4), CONFIG, patch_size=3)


class TestLabels:
    def test_keeps_unlabelled_pixels_as_ignore_value(self):
        rasters = chip(2)
        rasters.label[0, 0] = LABEL_NO_DATA
        (patch,) = cut_patches(rasters, CONFIG, patch_size=2)
        assert patch.label[0, 0] == LABEL_NO_DATA

    def test_ignores_pixels_without_backscatter(self):
        rasters = chip(2)
        rasters.label[0, 1] = 1
        rasters.s1_db[1, 0, 1] = np.nan
        (patch,) = cut_patches(rasters, CONFIG, patch_size=2)
        assert patch.label[0, 1] == LABEL_NO_DATA
        assert patch.image[:, 0, 1].tolist() == [0.0, 0.0]


class TestFractions:
    def test_valid_fraction_counts_labelled_pixels_with_backscatter(self):
        rasters = chip(2)
        rasters.label[0, 0] = LABEL_NO_DATA
        rasters.s1_db[0, 1, 1] = np.nan
        (patch,) = cut_patches(rasters, CONFIG, patch_size=2)
        assert patch.valid_fraction == 0.5

    def test_water_fractions_are_shares_of_the_patch_area(self):
        rasters = chip(2)
        rasters.label[0, :] = 1
        rasters.permanent_water[1, 1] = 1
        (patch,) = cut_patches(rasters, CONFIG, patch_size=2)
        assert (patch.water_fraction, patch.permanent_water_fraction) == (0.5, 0.25)
