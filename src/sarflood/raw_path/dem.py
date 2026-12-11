"""The DEM for one Scene: NASADEM (reprocessed SRTM, 1") resampled onto the Scene grid.

sarsen geocodes onto the DEM's grid, so this DEM fixes the Scene's pixels. NASADEM heights are
above the EGM96 geoid; sarsen treats EPSG:4326 heights as ellipsoidal, so they are converted to
WGS 84 ellipsoid heights here (up to ±100 m, which would shift pixels by tens of metres). The
EGM96 grid comes from the PROJ network (cdn.proj.org) unless installed locally; without it, PROJ
silently skips the vertical shift, so `GeoidModelMissingError` is raised instead.
"""

import math
import urllib.error
from collections.abc import Callable
from pathlib import Path

import numpy as np

from sarflood.ingest.http import get_json
from sarflood.ingest.product_search import PC_STAC_URL
from sarflood.raw_path.grid import BoundingBox, SceneGrid

NASADEM_COLLECTION = "nasadem"
NASADEM_ASSET = "elevation"
DEM_SOURCE = "NASADEM_HGT v001 (Planetary Computer), EGM96 -> WGS 84 ellipsoid"
GEOID_HEIGHTS_CRS = "EPSG:4326+5773"  # lon/lat + EGM96 height
ELLIPSOID_HEIGHTS_CRS = "EPSG:4979"  # lon/lat + WGS 84 ellipsoidal height
EGM96_UNDULATION_AT_ORIGIN_M = 17.16  # geoid above the ellipsoid at (0°, 0°)
SEA_LEVEL_M = 0.0  # where no NASADEM tile exists (open sea)


class GeoidModelMissingError(RuntimeError):
    """PROJ cannot convert EGM96 heights: the geoid grid is neither installed nor downloadable."""


def nasadem_tile_ids(box: BoundingBox) -> list[str]:
    """NASADEM 1° tiles are named after their south-west corner, e.g. n10w002, s15w066."""
    return [
        f"{_hemisphere(lat, 'n', 's')}{abs(lat):02d}{_hemisphere(lon, 'e', 'w')}{abs(lon):03d}"
        for lat in range(math.floor(box.south), math.ceil(box.north))
        for lon in range(math.floor(box.west), math.ceil(box.east))
    ]


def _hemisphere(degree: int, positive: str, negative: str) -> str:
    return positive if degree >= 0 else negative


def fetch_nasadem_item(tile_id: str) -> dict | None:
    """The tile's STAC item, or None where NASADEM has no tile (open sea)."""
    url = f"{PC_STAC_URL}/collections/{NASADEM_COLLECTION}/items/NASADEM_HGT_{tile_id}"
    try:
        return get_json(url)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def write_scene_dem(
    box: BoundingBox,
    grid: SceneGrid,
    destination: Path,
    fetch_item: Callable[[str], dict | None] = fetch_nasadem_item,
) -> Path:
    """Write ellipsoidal heights on `grid` as a float32 GeoTIFF; returns `destination`."""
    heights = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    for tile_id in nasadem_tile_ids(box):
        item = fetch_item(tile_id)
        if item is not None:
            _paste_tile(heights, _signed(item["assets"][NASADEM_ASSET]["href"]), grid)
    heights[np.isnan(heights)] = SEA_LEVEL_M
    _write(destination, to_ellipsoid_heights(heights, grid), grid)
    return destination


def to_ellipsoid_heights(geoid_heights: np.ndarray, grid: SceneGrid) -> np.ndarray:
    import pyproj  # local import: only the Raw path needs it

    pyproj.network.set_network_enabled(active=True)
    transformer = pyproj.Transformer.from_crs(
        GEOID_HEIGHTS_CRS, ELLIPSOID_HEIGHTS_CRS, always_xy=True
    )
    _check_geoid_model(transformer)
    lons, lats = np.meshgrid(grid.pixel_centre_lons(), grid.pixel_centre_lats())
    _, _, heights = transformer.transform(lons, lats, geoid_heights.astype(np.float64))
    return heights.astype(np.float32)


def _check_geoid_model(transformer) -> None:
    _, _, height = transformer.transform(0.0, 0.0, 0.0)
    if abs(height - EGM96_UNDULATION_AT_ORIGIN_M) > 1.0:
        raise GeoidModelMissingError(
            f"EGM96 -> ellipsoid at (0°, 0°) gave {height:.2f} m, expected "
            f"{EGM96_UNDULATION_AT_ORIGIN_M} m: PROJ lacks the EGM96 grid. Allow access to "
            "cdn.proj.org or install us_nga_egm96_15.tif into the PROJ data directory."
        )


def _paste_tile(heights: np.ndarray, href: str, grid: SceneGrid) -> None:
    """Bilinear-resample one tile onto the grid; keep heights already filled by other tiles."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    tile = np.full_like(heights, np.nan)
    with rasterio.open(href) as source:
        reproject(
            source=rasterio.band(source, 1),
            destination=tile,
            dst_transform=grid.transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    missing = np.isnan(heights)
    heights[missing] = tile[missing]


def _signed(href: str) -> str:
    import planetary_computer  # local import: only the Roihu container has it

    return planetary_computer.sign_url(href)


def _write(destination: Path, heights: np.ndarray, grid: SceneGrid) -> None:
    import rasterio

    profile = {
        "driver": "GTiff",
        "count": 1,
        "height": grid.height,
        "width": grid.width,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": grid.transform,
    }
    with rasterio.open(destination, "w", **profile) as dataset:
        dataset.write(heights, 1)
        dataset.update_tags(SOURCE=DEM_SOURCE, HEIGHTS="WGS 84 ellipsoid")
