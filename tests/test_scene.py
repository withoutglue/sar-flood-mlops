"""Reading a Scene from `landing/` and enforcing the inference input contract."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sarflood.scene import (
    CONTRACT_SAMPLE_SIDE,
    GEE_PROCESSING_CHAIN,
    SceneContractError,
    read_scene,
)

PIXEL_DEG = 8.983152841195215e-05  # 10 m at the equator, as in the Sen1Floods11 Chips
TRANSFORM = from_origin(-65.0, -14.0, PIXEL_DEG, PIXEL_DEG)


def sigma0_db(rows: int = 8, cols: int = 6, vv: float = -12.0, vh: float = -20.0) -> np.ndarray:
    return np.stack([np.full((rows, cols), vv), np.full((rows, cols), vh)]).astype(np.float32)


def write_scene(path: Path, pixels: np.ndarray, **overrides) -> Path:
    tags = overrides.pop("tags", {})
    bands, rows, cols = pixels.shape
    profile = {
        "driver": "GTiff",
        "count": bands,
        "height": rows,
        "width": cols,
        "dtype": pixels.dtype.name,
        "crs": "EPSG:4326",
        "transform": TRANSFORM,
        **overrides,
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(pixels)
        dataset.update_tags(**tags)
    return path


class TestAcceptedScene:
    def test_reads_backscatter_and_georeferencing(self, tmp_path):
        scene = read_scene(write_scene(tmp_path / "Bolivia_103757_S1Hand.tif", sigma0_db()))
        assert scene.scene_id == "Bolivia_103757_S1Hand"
        assert scene.path == tmp_path / "Bolivia_103757_S1Hand.tif"
        assert scene.shape == (8, 6)
        assert scene.crs == "EPSG:4326"
        assert scene.transform == TRANSFORM

    def test_declared_nodata_value_becomes_nan(self, tmp_path):
        pixels = sigma0_db()
        pixels[1, 0, 0] = -9999.0
        scene = read_scene(write_scene(tmp_path / "s.tif", pixels, nodata=-9999.0))
        db = scene.read()
        assert np.isnan(db[1, 0, 0]) and np.isfinite(db[0, 0, 0])

    def test_processing_chain_version_comes_from_the_tag(self, tmp_path):
        tags = {"PROCESSING_CHAIN_VERSION": "raw-path-0.1"}
        scene = read_scene(write_scene(tmp_path / "s.tif", sigma0_db(), tags=tags))
        assert scene.processing_chain_version == "raw-path-0.1"

    def test_untagged_scene_is_a_gee_chip(self, tmp_path):
        scene = read_scene(write_scene(tmp_path / "s.tif", sigma0_db()))
        assert scene.processing_chain_version == GEE_PROCESSING_CHAIN


class TestStrips:
    def test_strips_cover_the_scene_top_to_bottom_with_a_shorter_last_strip(self, tmp_path):
        pixels = np.arange(2 * 10 * 3, dtype=np.float32).reshape(2, 10, 3) / 10 - 15.0
        scene = read_scene(write_scene(tmp_path / "s.tif", pixels))
        strips = list(scene.strips(rows=4))
        assert [strip.first_row for strip in strips] == [0, 4, 8]
        assert [strip.db.shape for strip in strips] == [(2, 4, 3), (2, 4, 3), (2, 2, 3)]
        np.testing.assert_array_equal(np.concatenate([s.db for s in strips], axis=1), pixels)

    def test_strips_turn_declared_nodata_into_nan(self, tmp_path):
        pixels = sigma0_db()
        pixels[0, 7, 5] = -9999.0
        scene = read_scene(write_scene(tmp_path / "s.tif", pixels, nodata=-9999.0))
        last = list(scene.strips(rows=8))[-1]
        assert last.db.dtype == np.float32 and np.isnan(last.db[0, 7, 5])

    def test_read_gives_the_whole_scene(self, tmp_path):
        pixels = sigma0_db(rows=5, cols=4)
        scene = read_scene(write_scene(tmp_path / "s.tif", pixels))
        np.testing.assert_array_equal(scene.read(), pixels)


class TestRejectedScene:
    def test_wrong_band_count(self, tmp_path):
        path = write_scene(tmp_path / "s.tif", sigma0_db()[:1])
        with pytest.raises(SceneContractError, match="2 bands"):
            read_scene(path)

    def test_projected_crs(self, tmp_path):
        utm = from_origin(500_000, 8_400_000, 10, 10)
        path = write_scene(tmp_path / "s.tif", sigma0_db(), crs="EPSG:32719", transform=utm)
        with pytest.raises(SceneContractError, match="EPSG:4326"):
            read_scene(path)

    def test_coarser_than_10_m(self, tmp_path):
        coarse = from_origin(-65.0, -14.0, 2 * PIXEL_DEG, 2 * PIXEL_DEG)
        path = write_scene(tmp_path / "s.tif", sigma0_db(), transform=coarse)
        with pytest.raises(SceneContractError, match="10 m"):
            read_scene(path)

    def test_linear_backscatter(self, tmp_path):
        path = write_scene(tmp_path / "s.tif", sigma0_db(vv=0.06, vh=0.01))
        with pytest.raises(SceneContractError, match="dB"):
            read_scene(path)

    def test_values_beyond_the_db_range(self, tmp_path):
        path = write_scene(tmp_path / "s.tif", sigma0_db(vv=-80.0))
        with pytest.raises(SceneContractError, match="dB"):
            read_scene(path)

    def test_scene_without_backscatter(self, tmp_path):
        path = write_scene(tmp_path / "s.tif", sigma0_db(vv=np.nan, vh=np.nan))
        with pytest.raises(SceneContractError, match="no backscatter"):
            read_scene(path)

    def test_linear_backscatter_in_a_scene_larger_than_the_contract_sample(self, tmp_path):
        rows = 3 * CONTRACT_SAMPLE_SIDE
        path = write_scene(tmp_path / "s.tif", sigma0_db(rows=rows, cols=4, vv=0.06, vh=0.01))
        with pytest.raises(SceneContractError, match="dB"):
            read_scene(path)

    def test_file_that_is_not_a_geotiff(self, tmp_path):
        path = tmp_path / "notes.tif"
        path.write_text("not a raster")
        with pytest.raises(SceneContractError, match="notes: not a readable GeoTIFF"):
            read_scene(path)

    def test_message_names_the_scene_and_every_violation(self, tmp_path):
        utm = from_origin(500_000, 8_400_000, 10, 10)
        pixels = sigma0_db(vv=0.06, vh=0.01)[:1]
        path = write_scene(tmp_path / "bad.tif", pixels, crs="EPSG:32719", transform=utm)
        with pytest.raises(SceneContractError) as error:
            read_scene(path)
        message = str(error.value)
        assert "bad" in message and "2 bands" in message and "EPSG:4326" in message
