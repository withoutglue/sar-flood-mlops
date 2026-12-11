"""A shifted copy of a Scene: the input that fires the drift alert on purpose."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from sarflood.scene import read_scene
from sarflood.synthetic_drift import write_shifted_scene

PIXEL_DEG = 8.983152841195215e-05  # 10 m at the equator


def sigma0_db(vv: float = -12.0, vh: float = -20.0) -> np.ndarray:
    return np.stack([np.full((8, 6), vv), np.full((8, 6), vh)]).astype(np.float32)


def write_scene(path: Path, pixels: np.ndarray, **profile) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=2,
        height=8,
        width=6,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-65.0, -14.0, PIXEL_DEG, PIXEL_DEG),
        **profile,
    ) as dataset:
        dataset.write(pixels)
    return path


class TestShiftedScene:
    def test_adds_the_offset_to_every_band_and_still_meets_the_contract(self, tmp_path):
        source = write_scene(tmp_path / "Bolivia_103757_S1Hand.tif", sigma0_db(vv=-12, vh=-20))
        target = write_shifted_scene(source, tmp_path / "shifted.tif", offset_db=4.0)
        scene = read_scene(target)
        np.testing.assert_array_equal(scene.read()[0], -8.0)
        np.testing.assert_array_equal(scene.read()[1], -16.0)
        original = read_scene(source)
        assert (scene.crs, scene.transform) == (original.crs, original.transform)

    def test_pixels_without_data_stay_without_data(self, tmp_path):
        pixels = sigma0_db()
        pixels[0, 0, 0] = np.nan
        pixels[1, 1, 1] = -9999.0
        source = write_scene(tmp_path / "source.tif", pixels, nodata=-9999.0)
        scene = read_scene(write_shifted_scene(source, tmp_path / "shifted.tif", offset_db=4.0))
        db = scene.read()
        assert np.isnan(db[0, 0, 0]) and np.isnan(db[1, 1, 1])
        assert np.isfinite(db).sum() == pixels.size - 2

    def test_processing_chain_version_names_the_shift(self, tmp_path):
        source = write_scene(tmp_path / "source.tif", sigma0_db())
        scene = read_scene(write_shifted_scene(source, tmp_path / "shifted.tif", offset_db=4.0))
        assert scene.processing_chain_version == "sen1floods11-gee+shift4.0dB"
