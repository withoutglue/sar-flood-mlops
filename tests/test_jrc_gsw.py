"""JRC Global Surface Water occurrence: tiles for a footprint, cached download, Permanent water
on the Scene grid."""

import urllib.error
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sarflood.ingest.jrc_gsw import (
    GSW_OCCURRENCE_URL,
    GswTile,
    cache_gsw_tiles,
    gsw_tiles_covering,
    permanent_water,
)
from sarflood.scene import PIXEL_SIZE_DEG


class TestTilesCovering:
    def test_a_footprint_inside_one_tile_needs_that_tile_named_by_its_north_west_corner(self):
        # Coimbra, Portugal
        assert gsw_tiles_covering(west=-8.6, south=40.1, east=-8.2, north=40.4) == [
            GswTile(west=-10, north=50)
        ]
        assert GswTile(west=-10, north=50).file_name == "occurrence_10W_50Nv1_4_2021.tif"

    def test_tiles_south_of_the_equator_and_at_zero_degrees_are_named_like_gsw(self):
        assert GswTile(west=-80, north=-10).file_name == "occurrence_80W_10Sv1_4_2021.tif"
        assert GswTile(west=0, north=0).file_name == "occurrence_0E_0Nv1_4_2021.tif"

    def test_a_footprint_across_a_tile_corner_needs_all_four_tiles(self):
        # Machala, Ecuador, moved to straddle 80 W and 0 N
        tiles = gsw_tiles_covering(west=-80.2, south=-0.3, east=-79.8, north=0.2)
        assert tiles == [
            GswTile(west=-90, north=10),
            GswTile(west=-80, north=10),
            GswTile(west=-90, north=0),
            GswTile(west=-80, north=0),
        ]

    def test_a_footprint_ending_exactly_on_a_tile_edge_does_not_need_the_next_tile(self):
        assert gsw_tiles_covering(west=0.5, south=40.0, east=10.0, north=40.5) == [
            GswTile(west=0, north=50)
        ]


def not_found(url: str) -> bytes:
    raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)


class TestCachedTiles:
    def test_a_missing_tile_is_downloaded_into_the_cache(self, tmp_path):
        fetched = []

        def fetch(url: str) -> bytes:
            fetched.append(url)
            return b"tile bytes"

        (path,) = cache_gsw_tiles([GswTile(west=-10, north=50)], tmp_path, fetch)
        assert path == tmp_path / "occurrence_10W_50Nv1_4_2021.tif"
        assert path.read_bytes() == b"tile bytes"
        assert fetched == [f"{GSW_OCCURRENCE_URL}/occurrence_10W_50Nv1_4_2021.tif"]

    def test_a_cached_tile_is_not_downloaded_again(self, tmp_path):
        (tmp_path / "occurrence_10W_50Nv1_4_2021.tif").write_bytes(b"cached")
        (path,) = cache_gsw_tiles([GswTile(west=-10, north=50)], tmp_path, not_found)
        assert path.read_bytes() == b"cached"

    def test_a_tile_gsw_does_not_have_is_all_sea(self, tmp_path):
        assert cache_gsw_tiles([GswTile(west=-40, north=40)], tmp_path, not_found) == []
        assert list(tmp_path.iterdir()) == []

    def test_other_download_errors_are_raised_not_taken_as_sea(self, tmp_path):
        def forbidden(url: str) -> bytes:
            raise urllib.error.HTTPError(url, 403, "Forbidden", hdrs=None, fp=None)

        with pytest.raises(urllib.error.HTTPError):
            cache_gsw_tiles([GswTile(west=-10, north=50)], tmp_path, forbidden)


GSW_PIXEL_DEG = 0.00025


def gsw_tile_file(path: Path, west: float, north: float, occurrence: np.ndarray) -> Path:
    """A small stand-in for a GSW tile: uint8 occurrence at the GSW pixel size."""
    rows, cols = occurrence.shape
    profile = {
        "driver": "GTiff",
        "count": 1,
        "height": rows,
        "width": cols,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": from_origin(west, north, GSW_PIXEL_DEG, GSW_PIXEL_DEG),
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(occurrence, 1)
    return path


class TestPermanentWater:
    """Scene pixels (10 m, about 0.0000898 degrees) take the GSW pixel their centre falls in.
    GSW pixel edges fall at Scene pixel 2.78, 5.57, 8.35 and 11.13 from the tile edge."""

    def test_each_scene_pixel_takes_the_gsw_pixel_under_its_centre(self, tmp_path):
        tile = gsw_tile_file(
            tmp_path / "t.tif", -10, 50, np.array([[10, 80, 255, 0]], dtype=np.uint8)
        )
        grid = from_origin(-10, 50, PIXEL_SIZE_DEG, PIXEL_SIZE_DEG)
        permanent = permanent_water([tile], grid, (1, 11), min_occurrence=50)
        # GSW column:  0  0  0  1  1  1  2  2  3  3  3
        expected = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
        assert permanent.tolist() == [[bool(value) for value in expected]]

    def test_rows_are_mapped_from_north_to_south(self, tmp_path):
        tile = gsw_tile_file(tmp_path / "t.tif", -10, 50, np.array([[80], [0]], dtype=np.uint8))
        grid = from_origin(-10, 50, PIXEL_SIZE_DEG, PIXEL_SIZE_DEG)
        permanent = permanent_water([tile], grid, (6, 1), min_occurrence=50)
        assert permanent[:, 0].tolist() == [True, True, True, False, False, False]

    def test_the_threshold_is_inclusive(self, tmp_path):
        tile = gsw_tile_file(tmp_path / "t.tif", -10, 50, np.array([[49, 50]], dtype=np.uint8))
        grid = from_origin(-10, 50, GSW_PIXEL_DEG, GSW_PIXEL_DEG)
        assert permanent_water([tile], grid, (1, 2), min_occurrence=50).tolist() == [[False, True]]

    def test_scene_pixels_outside_every_tile_are_sea(self, tmp_path):
        tile = gsw_tile_file(tmp_path / "t.tif", -10, 50, np.zeros((1, 4), dtype=np.uint8))
        grid = from_origin(-10, 50, PIXEL_SIZE_DEG, PIXEL_SIZE_DEG)
        permanent = permanent_water([tile], grid, (1, 12), min_occurrence=50)
        assert not permanent[0, :11].any() and permanent[0, 11]
        assert permanent_water([], grid, (2, 3), min_occurrence=50).all()

    def test_a_scene_across_two_tiles_reads_each_side_from_its_own_tile(self, tmp_path):
        west = gsw_tile_file(tmp_path / "w.tif", -0.001, 50, np.zeros((1, 4), dtype=np.uint8))
        east = gsw_tile_file(tmp_path / "e.tif", 0.0, 50, np.full((1, 4), 100, dtype=np.uint8))
        grid = from_origin(-0.0005, 50, PIXEL_SIZE_DEG, PIXEL_SIZE_DEG)
        permanent = permanent_water([west, east], grid, (1, 11), min_occurrence=50)
        # Pixel 5's centre is at -0.0000059 degrees, pixel 6's at +0.0000839.
        assert permanent[0].tolist() == [False] * 6 + [True] * 5
