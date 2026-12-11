"""The part of a Product's image that a Scene box needs, found from its GCP grid."""

import numpy as np
import pytest

from sarflood.raw_path.grid import BoundingBox
from sarflood.raw_path.window import GcpGrid, measurement_window

# 6 × 6 GCPs, 1° apart: GCP (row r, col c) at lon 10 + c, lat 50 + r; image lines/pixels 0-500
GCPS = GcpGrid(
    lines=np.arange(6) * 100,
    pixels=np.arange(6) * 100,
    latitude=np.repeat(50.0 + np.arange(6), 6).reshape(6, 6),
    longitude=np.tile(10.0 + np.arange(6), 6).reshape(6, 6),
)


def test_window_spans_two_gcp_cells_beyond_the_gcps_inside_the_box():
    # GCPs at cols 2-3 (lon 12-13), rows 2 (lat 52) are inside
    lines, pixels = measurement_window(GCPS, BoundingBox(11.5, 51.5, 13.5, 52.5))
    assert (lines.start, lines.stop) == (0, 401)
    assert (pixels.start, pixels.stop) == (0, 501)


def test_small_box_between_gcps_gets_the_cells_around_its_nearest_gcp():
    lines, pixels = measurement_window(GCPS, BoundingBox(12.6, 52.6, 12.8, 52.8))
    # nearest GCP to the centre (12.7, 52.7) is row 3, col 3
    assert (lines.start, lines.stop) == (100, 501)
    assert (pixels.start, pixels.stop) == (100, 501)


def test_box_outside_the_product_is_an_error():
    with pytest.raises(ValueError, match="outside"):
        measurement_window(GCPS, BoundingBox(30.0, 0.0, 31.0, 1.0))
