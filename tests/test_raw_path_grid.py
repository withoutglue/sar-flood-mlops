"""The Scene grid: where Raw path pixels land, so they line up with the Chips' grid."""

import numpy as np
import pytest

from sarflood.raw_path.grid import BoundingBox, footprint_box, scene_grid

CHIP_PIXEL_DEG = 8.983152841195215e-05  # 10 m at the equator, as in the Sen1Floods11 Chips
GHANA_BOX = BoundingBox(west=-1.1039, south=10.3026, east=-1.0579, north=10.3486)


def edges(grid):
    west, north = grid.transform @ (0, 0)
    east, south = grid.transform @ (grid.width, grid.height)
    return west, south, east, north


def test_pixels_are_the_chip_pixel_size_and_north_up():
    transform = scene_grid(GHANA_BOX).transform
    assert transform.a == pytest.approx(CHIP_PIXEL_DEG, rel=1e-9)
    assert transform.e == pytest.approx(-CHIP_PIXEL_DEG, rel=1e-9)
    assert transform.b == transform.d == 0


def test_edges_snap_to_whole_pixels_from_the_origin():
    # Any two grids built this way share pixel edges, like GEE exports in EPSG:4326
    for edge in edges(scene_grid(GHANA_BOX)):
        assert edge / CHIP_PIXEL_DEG == pytest.approx(round(edge / CHIP_PIXEL_DEG), abs=1e-6)


def test_grid_covers_the_box_by_less_than_one_extra_pixel_per_side():
    west, south, east, north = edges(scene_grid(GHANA_BOX))
    outside = np.array(
        [GHANA_BOX.west - west, GHANA_BOX.south - south, east - GHANA_BOX.east,
         north - GHANA_BOX.north]
    )  # fmt: skip
    assert np.all(outside >= 0)
    assert np.all(outside < CHIP_PIXEL_DEG)


def test_box_must_have_area():
    with pytest.raises(ValueError, match="west < east"):
        scene_grid(BoundingBox(west=1.0, south=0.0, east=1.0, north=1.0))


def test_chip_footprint_wkt_gives_its_bounding_box():
    wkt = "POLYGON ((-1.05 10.30, -1.05 10.35, -1.10 10.35, -1.10 10.30, -1.05 10.30))"
    assert footprint_box(wkt) == BoundingBox(west=-1.10, south=10.30, east=-1.05, north=10.35)


def test_buffered_box_grows_on_every_side():
    box = BoundingBox(west=0.0, south=0.0, east=1.0, north=1.0).buffered(0.5)
    assert box == BoundingBox(west=-0.5, south=-0.5, east=1.5, north=1.5)
