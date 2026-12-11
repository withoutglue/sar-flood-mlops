"""A Scene read from `landing/`, checked against the inference input contract.

The contract: a GeoTIFF with two bands (VV, VH) of sigma0 dB, in EPSG:4326 at 10 m, the same
form as the Sen1Floods11 Chips. A file that breaks it raises `SceneContractError` naming every
violation, so it is never predicted.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.errors import RasterioIOError

from sarflood.data.chip_checks import DB_PERCENTILES, SANE_DB_RANGE
from sarflood.preprocess.chips import CHANNELS

EXPECTED_EPSG = 4326
PIXEL_SIZE_M = 10.0
EARTH_EQUATORIAL_RADIUS_M = 6_378_137.0  # WGS 84
# At the equator; the Chips (GEE exports at 10 m in EPSG:4326) use this fixed degree spacing.
METERS_PER_DEGREE = 2 * math.pi * EARTH_EQUATORIAL_RADIUS_M / 360
PIXEL_SIZE_DEG = PIXEL_SIZE_M / METERS_PER_DEGREE
PIXEL_SIZE_TOLERANCE = 0.01  # relative
PROCESSING_CHAIN_TAG = "PROCESSING_CHAIN_VERSION"
GEE_PROCESSING_CHAIN = "sen1floods11-gee"  # untagged Scenes are Sen1Floods11 Chips


class SceneContractError(ValueError):
    """The file is not a Scene: it breaks the inference input contract."""


@dataclass(frozen=True)
class Scene:
    scene_id: str
    path: Path
    db: np.ndarray  # (2, rows, cols) float32 sigma0 dB [VV, VH], NaN = no data
    crs: str
    transform: Affine
    processing_chain_version: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.db.shape[1:]


def scene_id(path: Path) -> str:
    """A Scene is identified by its file name without extension."""
    return path.stem


def read_scene(path: Path) -> Scene:
    try:
        with rasterio.open(path) as dataset:
            db = dataset.read(masked=True).astype(np.float32).filled(np.nan)
            crs, transform = dataset.crs, dataset.transform
            tags = dataset.tags()
    except RasterioIOError as error:
        raise SceneContractError(f"{scene_id(path)}: not a readable GeoTIFF: {error}") from None
    violations = contract_violations(db, crs, transform)
    if violations:
        raise SceneContractError(f"{scene_id(path)}: not a Scene: " + "; ".join(violations))
    return Scene(
        scene_id=scene_id(path),
        path=path,
        db=db,
        crs=crs.to_string(),
        transform=transform,
        processing_chain_version=tags.get(PROCESSING_CHAIN_TAG, GEE_PROCESSING_CHAIN),
    )


def contract_violations(db: np.ndarray, crs: CRS | None, transform: Affine) -> list[str]:
    violations = []
    if db.shape[0] != len(CHANNELS):
        violations.append(f"expected 2 bands (VV, VH), got {db.shape[0]}")
    if crs is None or crs.to_epsg() != EXPECTED_EPSG:
        violations.append(f"expected CRS EPSG:{EXPECTED_EPSG}, got {crs}")
    elif not _is_10_m_grid(transform):
        violations.append(
            f"expected a north-up 10 m grid ({PIXEL_SIZE_DEG:.4e} deg), "
            f"got pixel size ({transform.a:.4e}, {transform.e:.4e}) deg"
        )
    violations.extend(_db_violations(db))
    return violations


def _is_10_m_grid(transform: Affine) -> bool:
    north_up = transform.b == 0 and transform.d == 0 and transform.e < 0
    return north_up and all(
        abs(abs(size) / PIXEL_SIZE_DEG - 1) <= PIXEL_SIZE_TOLERANCE
        for size in (transform.a, transform.e)
    )


def _db_violations(db: np.ndarray) -> list[str]:
    """dB backscatter has a negative median; linear power and amplitude never do."""
    violations = []
    low_bound, high_bound = SANE_DB_RANGE
    for band_index, band in enumerate(db):
        finite = band[np.isfinite(band)]
        if finite.size == 0:
            violations.append(f"band {band_index + 1} has no backscatter")
            continue
        low, median, high = np.percentile(finite, (DB_PERCENTILES[0], 50, DB_PERCENTILES[1]))
        if not (low_bound <= low and high <= high_bound and median < 0):
            violations.append(
                f"band {band_index + 1} does not look like sigma0 dB: "
                f"p{DB_PERCENTILES[0]} {low:.1f}, median {median:.1f}, "
                f"p{DB_PERCENTILES[1]} {high:.1f}; expected within {SANE_DB_RANGE} dB "
                "with a negative median"
            )
    return violations
