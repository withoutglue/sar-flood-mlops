from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sarflood.data.chip_checks import (
    EXPECTED_SHAPE,
    Check,
    ChipFiles,
    Raster,
    check_chip,
    failed_checks,
    read_raster,
    valid_fraction,
)

ROWS, COLS = EXPECTED_SHAPE
PIXEL_DEG = 8.983e-5


def s1_pixels(vv: float = -12.0, vh: float = -20.0) -> np.ndarray:
    return np.stack([np.full(EXPECTED_SHAPE, vv), np.full(EXPECTED_SHAPE, vh)]).astype("float32")


def label_pixels(value: int = 0) -> np.ndarray:
    return np.full((1, *EXPECTED_SHAPE), value, dtype="int16")


def good_s1() -> Raster:
    return Raster(crs="EPSG:4326", pixels=s1_pixels())


def good_label() -> Raster:
    return Raster(crs="EPSG:4326", pixels=label_pixels())


def write_geotiff(path: Path, pixels: np.ndarray, crs: str = "EPSG:4326") -> Path:
    bands, rows, cols = pixels.shape
    profile = {
        "driver": "GTiff",
        "count": bands,
        "height": rows,
        "width": cols,
        "dtype": pixels.dtype.name,
        "crs": crs,
        "transform": from_origin(-65.0, -14.0, PIXEL_DEG, PIXEL_DEG),
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(pixels)
    return path


class TestFailedChecks:
    def test_good_chip_fails_nothing(self):
        assert failed_checks(good_s1(), good_label()) == []

    def test_wrong_crs(self):
        s1 = Raster(crs="EPSG:32719", pixels=s1_pixels())
        assert failed_checks(s1, good_label()) == [Check.CRS]

    def test_wrong_shape(self):
        label = Raster(crs="EPSG:4326", pixels=np.zeros((1, 256, 256), dtype="int16"))
        assert failed_checks(good_s1(), label) == [Check.SHAPE]

    def test_s1_without_vh_band(self):
        s1 = Raster(crs="EPSG:4326", pixels=s1_pixels()[:1])
        assert failed_checks(s1, good_label()) == [Check.BANDS]

    def test_label_value_outside_minus_one_zero_one(self):
        assert failed_checks(good_s1(), Raster("EPSG:4326", label_pixels(2))) == [
            Check.LABEL_VALUES
        ]

    def test_linear_backscatter_is_not_sane_db(self):
        s1 = Raster(crs="EPSG:4326", pixels=s1_pixels(vv=50.0, vh=40.0))
        assert failed_checks(s1, good_label()) == [Check.DB_RANGE]

    def test_all_nan_s1_fails_db_range(self):
        s1 = Raster(crs="EPSG:4326", pixels=s1_pixels(vv=np.nan, vh=np.nan))
        assert failed_checks(s1, good_label()) == [Check.DB_RANGE]


class TestValidFraction:
    def test_counts_pixels_valid_in_both_bands_and_labelled(self):
        s1 = s1_pixels()
        s1[1, :, : COLS // 2] = np.nan
        label = label_pixels()
        label[0, : ROWS // 2, :] = -1
        assert valid_fraction(Raster("EPSG:4326", s1), Raster("EPSG:4326", label)) == 0.25

    def test_is_zero_when_shapes_differ(self):
        label = Raster(crs="EPSG:4326", pixels=np.zeros((1, 2, 2), dtype="int16"))
        assert valid_fraction(good_s1(), label) == 0.0


class TestReadRaster:
    def test_reads_crs_and_all_bands(self, tmp_path: Path):
        raster = read_raster(write_geotiff(tmp_path / "s1.tif", s1_pixels()))
        assert raster.crs == "EPSG:4326"
        assert raster.pixels.shape == (2, *EXPECTED_SHAPE)


class TestCheckChip:
    @pytest.fixture
    def chip_files(self, tmp_path: Path) -> ChipFiles:
        return ChipFiles(
            chip_id="Bolivia_1",
            s1_path=write_geotiff(tmp_path / "s1.tif", s1_pixels()),
            label_path=write_geotiff(tmp_path / "label.tif", label_pixels(1)),
        )

    def test_good_chip_passes_with_metrics(self, chip_files: ChipFiles):
        result = check_chip(chip_files)
        assert (result.chip_id, result.failed_checks, result.valid_fraction) == (
            "Bolivia_1",
            [],
            1.0,
        )
        assert (result.db_p5, result.db_p95) == pytest.approx((-20.0, -12.0))

    def test_missing_label_fails_every_check(self, chip_files: ChipFiles, tmp_path: Path):
        missing = ChipFiles(chip_files.chip_id, chip_files.s1_path, tmp_path / "absent.tif")
        result = check_chip(missing)
        assert result.failed_checks == list(Check)
        assert (result.valid_fraction, result.db_p5, result.db_p95) == (0.0, None, None)
