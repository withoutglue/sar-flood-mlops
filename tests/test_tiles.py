"""Cutting a Scene into Tiles and stitching Tile masks back into a Scene-sized Water mask."""

import numpy as np

from sarflood.preprocess.tiles import cut_tiles, stitch_tiles


def scene_db(rows: int, cols: int) -> np.ndarray:
    """A (2, rows, cols) Scene whose VV value is the pixel's index, so positions are traceable."""
    vv = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    return np.stack([vv, -vv])


class TestCutTiles:
    def test_scene_that_tiles_exactly_gives_full_tiles_row_by_row(self):
        tiles = cut_tiles(scene_db(4, 6), tile_size=2)
        assert tiles.shape == (6, 2, 2, 2)
        assert tiles[1, 0].tolist() == [[2, 3], [8, 9]]  # top row, second Tile

    def test_partial_tiles_at_scene_edges_are_padded_with_no_data(self):
        tiles = cut_tiles(scene_db(3, 3), tile_size=2)
        assert tiles.shape == (4, 2, 2, 2)
        bottom_right = tiles[3, 0]
        assert bottom_right[0, 0] == 8
        assert np.isnan(bottom_right[0, 1]) and np.isnan(bottom_right[1]).all()

    def test_scene_smaller_than_one_tile_gives_one_padded_tile(self):
        tiles = cut_tiles(scene_db(1, 1), tile_size=4)
        assert tiles.shape == (1, 2, 4, 4)
        assert np.isfinite(tiles[0, 0]).sum() == 1


class TestStitchTiles:
    def test_stitching_cut_tiles_gives_back_the_scene(self):
        db = scene_db(5, 7)
        vv_tiles = cut_tiles(db, tile_size=3)[:, 0]
        np.testing.assert_array_equal(stitch_tiles(vv_tiles, (5, 7)), db[0])

    def test_padding_is_cropped_away(self):
        masks = np.ones((4, 2, 2), dtype=np.uint8)
        stitched = stitch_tiles(masks, (3, 3))
        assert stitched.shape == (3, 3) and stitched.dtype == np.uint8
