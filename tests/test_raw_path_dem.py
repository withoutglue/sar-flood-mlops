"""Which NASADEM 1° tiles a Scene box needs."""

from sarflood.raw_path.dem import nasadem_tile_ids
from sarflood.raw_path.grid import BoundingBox


def test_box_inside_one_tile_names_its_south_west_corner():
    # Ghana Chip: lon -1.10…-1.05, lat 10.30…10.35
    assert nasadem_tile_ids(BoundingBox(-1.10, 10.30, -1.05, 10.35)) == ["n10w002"]


def test_box_across_a_tile_corner_needs_four_tiles():
    tiles = nasadem_tile_ids(BoundingBox(80.9, 6.9, 81.1, 7.1))
    assert sorted(tiles) == ["n06e080", "n06e081", "n07e080", "n07e081"]


def test_south_of_the_equator_counts_down_from_the_tile_north_edge():
    assert nasadem_tile_ids(BoundingBox(-65.5, -14.5, -65.2, -14.2)) == ["s15w066"]


def test_box_ending_on_a_tile_edge_does_not_need_the_next_tile():
    assert nasadem_tile_ids(BoundingBox(10.5, 50.5, 11.0, 51.0)) == ["n50e010"]
