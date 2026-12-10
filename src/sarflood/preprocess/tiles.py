"""Tiles: a Scene cut into square windows for inference, and the Tile masks stitched back.

The grid starts at the Scene's top-left pixel. Tiles at the right and bottom edges that stick
out of the Scene are padded with NaN, so the model marks the padding as no data; stitching
crops it away again. Tiles do not overlap.
"""

import math

import numpy as np

from sarflood.preprocess.chips import Window


def cut_tiles(db: np.ndarray, tile_size: int) -> np.ndarray:
    """(channels, rows, cols) Scene to (N, channels, tile_size, tile_size) Tiles, row by row."""
    channels, rows, cols = db.shape
    padded = np.full((channels, *_padded_shape((rows, cols), tile_size)), np.nan, dtype=db.dtype)
    padded[:, :rows, :cols] = db
    return np.stack(
        [padded[(slice(None), *window.slices)] for window in _grid((rows, cols), tile_size)]
    )


def stitch_tiles(tile_masks: np.ndarray, scene_shape: tuple[int, int]) -> np.ndarray:
    """(N, tile_size, tile_size) Tile masks, in `cut_tiles` order, to one (rows, cols) mask."""
    tile_size = tile_masks.shape[-1]
    grid = _grid(scene_shape, tile_size)
    if len(grid) != len(tile_masks):
        raise ValueError(f"{len(tile_masks)} Tiles do not cover a Scene of shape {scene_shape}")
    padded = np.empty(_padded_shape(scene_shape, tile_size), dtype=tile_masks.dtype)
    for window, mask in zip(grid, tile_masks, strict=True):
        padded[window.slices] = mask
    rows, cols = scene_shape
    return padded[:rows, :cols]


def _padded_shape(scene_shape: tuple[int, int], tile_size: int) -> tuple[int, int]:
    rows, cols = (math.ceil(side / tile_size) * tile_size for side in scene_shape)
    return rows, cols


def _grid(scene_shape: tuple[int, int], tile_size: int) -> list[Window]:
    rows, cols = _padded_shape(scene_shape, tile_size)
    return [
        Window(r, c, tile_size)
        for r in range(0, rows, tile_size)
        for c in range(0, cols, tile_size)
    ]
