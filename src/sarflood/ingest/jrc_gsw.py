"""JRC Global Surface Water (GSW) occurrence, the source of Permanent water for any Scene.

GSW v1.4 (1984-2021) is published as 10 x 10 degree GeoTIFF tiles in EPSG:4326 at 0.00025
degrees (about 28 m), named by their north-west corner. Each pixel is the share of observed
months with water, 0-100. Sea and other unmapped pixels are 255, and tiles that are all sea
do not exist (HTTP 404). Both count as Permanent water, so the sea is never Flood extent.
"""

import math
import os
import urllib.error
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.transform import array_bounds
from rasterio.windows import Window

from sarflood.ingest.http import HTTP

GSW_VERSION = "gsw-1.4-2021"
GSW_OCCURRENCE_URL = "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence"
TILE_DEGREES = 10
UNMAPPED = 255  # sea and anything else GSW does not map


@dataclass(frozen=True, order=True)
class GswTile:
    """One 10 x 10 degree occurrence tile, by its north-west corner in whole degrees."""

    west: int
    north: int

    @property
    def file_name(self) -> str:
        lon = f"{abs(self.west)}{'W' if self.west < 0 else 'E'}"
        lat = f"{abs(self.north)}{'S' if self.north < 0 else 'N'}"
        return f"occurrence_{lon}_{lat}v1_4_2021.tif"


def gsw_tiles_covering(west: float, south: float, east: float, north: float) -> list[GswTile]:
    """The tiles a lon/lat box touches, north to south, then west to east."""
    first_west = math.floor(west / TILE_DEGREES) * TILE_DEGREES
    last_west = math.ceil(east / TILE_DEGREES) * TILE_DEGREES - TILE_DEGREES
    first_north = math.ceil(north / TILE_DEGREES) * TILE_DEGREES
    last_north = math.floor(south / TILE_DEGREES) * TILE_DEGREES + TILE_DEGREES
    return [
        GswTile(west=tile_west, north=tile_north)
        for tile_north in range(first_north, last_north - 1, -TILE_DEGREES)
        for tile_west in range(first_west, last_west + 1, TILE_DEGREES)
    ]


def gsw_cache_dir(raw_volume: Path) -> Path:
    """Where downloaded GSW tiles are kept, inside the `raw` Volume."""
    return raw_volume / "jrc_gsw" / GSW_VERSION / "occurrence"


def cache_gsw_tiles(
    tiles: Iterable[GswTile], cache_dir: Path, fetch_bytes: Callable[[str], bytes]
) -> list[Path]:
    """Local paths of the tiles that exist, downloading the ones not cached yet. A tile GSW
    does not publish is all sea and has no path: pixels no tile covers are sea anyway."""
    paths = (_cached_tile(tile, cache_dir, fetch_bytes) for tile in tiles)
    return [path for path in paths if path is not None]


def _cached_tile(
    tile: GswTile, cache_dir: Path, fetch_bytes: Callable[[str], bytes]
) -> Path | None:
    path = cache_dir / tile.file_name
    if path.exists():
        return path
    try:
        data = fetch_bytes(f"{GSW_OCCURRENCE_URL}/{tile.file_name}")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    return _write_atomically(path, data)


def _write_atomically(destination: Path, data: bytes) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, destination)
    return destination


@dataclass(frozen=True)
class PermanentWaterSource:
    """Permanent water for any north-up EPSG:4326 grid, from GSW tiles cached in `cache_dir`
    (downloaded on first use)."""

    cache_dir: Path
    min_occurrence: int
    fetch_bytes: Callable[[str], bytes]

    @classmethod
    def from_raw_volume(cls, raw_volume: Path, min_occurrence: int) -> "PermanentWaterSource":
        """Tiles cached in the `raw` Volume, downloaded from GSW over HTTP."""
        return cls(gsw_cache_dir(raw_volume), min_occurrence, HTTP.fetch_bytes)

    def on_grid(self, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
        west, south, east, north = array_bounds(*shape, transform)
        tiles = gsw_tiles_covering(west=west, south=south, east=east, north=north)
        paths = cache_gsw_tiles(tiles, self.cache_dir, self.fetch_bytes)
        return permanent_water(paths, transform, shape, self.min_occurrence)


def permanent_water(
    tile_paths: Iterable[Path], transform: Affine, shape: tuple[int, int], min_occurrence: int
) -> np.ndarray:
    """Permanent water on a north-up EPSG:4326 grid, as a (rows, cols) bool array.

    Nearest neighbour: each grid pixel takes the GSW pixel under its centre. Both grids are
    axis-aligned in the same CRS, so that is a lookup by row and column index, no warp.
    Pixels no tile covers are sea, so Permanent water.
    """
    permanent = np.ones(shape, dtype=bool)
    lon, lat = _pixel_centres(transform, shape)
    for path in tile_paths:
        with rasterio.open(path) as tile:
            _fill_from_tile(permanent, tile, lon, lat, min_occurrence)
    return permanent


def _pixel_centres(transform: Affine, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = shape
    lon = transform.c + (np.arange(cols) + 0.5) * transform.a
    lat = transform.f + (np.arange(rows) + 0.5) * transform.e
    return lon, lat


def _fill_from_tile(
    permanent: np.ndarray, tile, lon: np.ndarray, lat: np.ndarray, min_occurrence: int
) -> None:
    tile_cols = np.floor((lon - tile.transform.c) / tile.transform.a).astype(np.int64)
    tile_rows = np.floor((lat - tile.transform.f) / tile.transform.e).astype(np.int64)
    in_cols = (tile_cols >= 0) & (tile_cols < tile.width)
    in_rows = (tile_rows >= 0) & (tile_rows < tile.height)
    if not (in_cols.any() and in_rows.any()):
        return
    cols, rows = tile_cols[in_cols], tile_rows[in_rows]
    col_off, row_off = cols.min(), rows.min()
    window = Window(col_off, row_off, cols.max() - col_off + 1, rows.max() - row_off + 1)
    occurrence = tile.read(1, window=window)[np.ix_(rows - row_off, cols - col_off)]
    permanent[np.ix_(in_rows, in_cols)] = (occurrence >= min_occurrence) | (occurrence == UNMAPPED)
