"""Parity check: a Raw path Scene against its GEE Chip, on the Chip's grid. Synthetic rasters."""

import numpy as np
import pytest
from affine import Affine

from sarflood.raw_path.parity import DbRaster, compare_on_chip_grid
from sarflood.scene import PIXEL_SIZE_DEG

CHIP_SIZE = 20
MARGIN = 7  # Scene pixels around the Chip on each side
CHIP_WEST, CHIP_NORTH = 100 * PIXEL_SIZE_DEG, 300 * PIXEL_SIZE_DEG


def chip_transform() -> Affine:
    return Affine(PIXEL_SIZE_DEG, 0, CHIP_WEST, 0, -PIXEL_SIZE_DEG, CHIP_NORTH)


def speckled_db(shape, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (10 * np.log10(rng.exponential(0.05, size=(2, *shape)))).astype(np.float32)


def scene_around(chip_db: np.ndarray, offset_db=(0.0, 0.0)) -> DbRaster:
    """A larger Scene on the same pixel grid whose Chip window holds `chip_db` + offset."""
    rows, cols = chip_db.shape[1:]
    db = speckled_db((rows + 2 * MARGIN, cols + 2 * MARGIN), seed=99)
    window = (slice(None), slice(MARGIN, MARGIN + rows), slice(MARGIN, MARGIN + cols))
    db[window] = chip_db + np.array(offset_db, dtype=np.float32)[:, None, None]
    transform = Affine(PIXEL_SIZE_DEG, 0, CHIP_WEST - MARGIN * PIXEL_SIZE_DEG,
                       0, -PIXEL_SIZE_DEG, CHIP_NORTH + MARGIN * PIXEL_SIZE_DEG)  # fmt: skip
    return DbRaster(db, transform)


def test_scene_equal_to_the_chip_on_its_window_passes_with_zero_difference():
    chip_db = speckled_db((CHIP_SIZE, CHIP_SIZE))
    parity = compare_on_chip_grid(scene_around(chip_db), DbRaster(chip_db, chip_transform()))
    assert parity.passed
    for pol in parity.polarisations:
        assert pol.median_abs_diff_db == pytest.approx(0, abs=1e-4)
        assert pol.valid_pixels == CHIP_SIZE * CHIP_SIZE


def test_an_offset_shows_as_bias_and_fails_only_past_one_db():
    chip_db = speckled_db((CHIP_SIZE, CHIP_SIZE))
    scene = scene_around(chip_db, offset_db=(0.5, -1.5))
    parity = compare_on_chip_grid(scene, DbRaster(chip_db, chip_transform()))
    vv, vh = parity.polarisations
    assert parity.difference_db.shape == chip_db.shape
    assert np.allclose(parity.difference_db[1], -1.5, atol=1e-4)  # the map: Scene − Chip
    assert (vv.bias_db, vh.bias_db) == (pytest.approx(0.5, abs=1e-4), pytest.approx(-1.5, abs=1e-4))
    assert (vv.median_abs_diff_db, vh.median_abs_diff_db) == (
        pytest.approx(0.5, abs=1e-4),
        pytest.approx(1.5, abs=1e-4),
    )
    assert vv.passed and not vh.passed


def test_no_data_in_either_raster_is_left_out():
    chip_db = speckled_db((CHIP_SIZE, CHIP_SIZE))
    scene = scene_around(chip_db, offset_db=(0.5, 0.5))
    scene.db[:, MARGIN : MARGIN + 3, :] = np.nan  # Scene swath edge: Chip rows 0-2
    scene.db[:, MARGIN + 3 : MARGIN + 6, :] = 40.0  # garbage, but the Chip has no data here
    chip_db = chip_db.copy()
    chip_db[:, 3:6, :] = np.nan
    vv, vh = compare_on_chip_grid(scene, DbRaster(chip_db, chip_transform())).polarisations
    assert vv.valid_pixels == vh.valid_pixels == (CHIP_SIZE - 6) * CHIP_SIZE
    assert vv.median_abs_diff_db == pytest.approx(0.5, abs=1e-4)


def test_a_scene_half_a_pixel_off_the_chip_grid_is_resampled_onto_it():
    # A dB ramp along columns (column c of the Chip = −20 + 0.1·c): bilinear is exact on it
    def ramp(rows, cols, first_col):
        db = -20 + 0.1 * (first_col + np.arange(cols, dtype=np.float32))
        return np.broadcast_to(db, (2, rows, cols)).copy()

    chip_db = ramp(CHIP_SIZE, CHIP_SIZE, 0)
    side = CHIP_SIZE + 2 * MARGIN
    scene_db = ramp(side, side, -MARGIN + 0.5)  # pixel centres half a pixel east of the Chip's
    transform = Affine(PIXEL_SIZE_DEG, 0, CHIP_WEST - (MARGIN - 0.5) * PIXEL_SIZE_DEG,
                       0, -PIXEL_SIZE_DEG, CHIP_NORTH + MARGIN * PIXEL_SIZE_DEG)  # fmt: skip
    scene = DbRaster(scene_db, transform)
    parity = compare_on_chip_grid(scene, DbRaster(chip_db, chip_transform()))
    for pol in parity.polarisations:
        assert pol.median_abs_diff_db == pytest.approx(0, abs=1e-3)


def test_pixel_noise_that_averages_out_over_5x5_blocks_shows_only_per_pixel():
    chip_db = np.full((2, CHIP_SIZE, CHIP_SIZE), -10.0, dtype=np.float32)
    # Scene power 0.1·(1 + d), d = −0.5 … +0.5 along each block's 5 columns: block mean 0.1
    d = np.tile([-0.5, -0.25, 0.0, 0.25, 0.5], CHIP_SIZE // 5)
    noisy_db = (10 * np.log10(0.1 * (1 + d)) + 10.0).astype(np.float32)  # minus Chip's −10 dB
    vv, _ = compare_on_chip_grid(
        scene_around(chip_db + noisy_db), DbRaster(chip_db, chip_transform())
    ).polarisations
    assert vv.median_abs_diff_db == pytest.approx(1.25, abs=0.01)  # |10·log10(1 − 0.25)|
    assert vv.block_median_abs_diff_db == pytest.approx(0, abs=1e-4)


def test_scene_pixels_at_the_noise_floor_are_counted_per_side():
    chip_db = speckled_db((CHIP_SIZE, CHIP_SIZE))
    scene = scene_around(chip_db)
    scene.db[1, MARGIN : MARGIN + 2, MARGIN : MARGIN + CHIP_SIZE] = -50.0  # 2 Chip rows of VH
    vv, vh = compare_on_chip_grid(scene, DbRaster(chip_db, chip_transform())).polarisations
    assert vv.scene_floor_fraction == 0
    assert vh.scene_floor_fraction == pytest.approx(2 / CHIP_SIZE)
    assert vh.chip_below_floor_fraction == 0
    assert vh.chip_min_db == pytest.approx(np.nanmin(chip_db[1]))


def test_a_scene_that_misses_the_chip_raises():
    chip_db = speckled_db((CHIP_SIZE, CHIP_SIZE))
    scene = scene_around(chip_db)
    scene.db[:] = np.nan
    with pytest.raises(ValueError, match="no valid pixel"):
        compare_on_chip_grid(scene, DbRaster(chip_db, chip_transform()))
