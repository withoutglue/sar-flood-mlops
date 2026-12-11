"""The Parity check: a Raw path Scene against the GEE Chip of the same Product, on the Chip's grid.

Pure numpy + rasterio, so it runs without a Product and without sarsen.
"""

from dataclasses import dataclass

import numpy as np
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject

from sarflood.preprocess.chips import CHANNELS
from sarflood.raw_path.radiometry import DB_FLOOR
from sarflood.scene import EXPECTED_EPSG

MAX_MEDIAN_ABS_DIFF_DB = 1.0  # the Parity check's tolerance, per polarisation
# Diagnostic only: averaging linear power over blocks removes most of the speckle and
# resampling noise, so what is left is a radiometric or geolocation offset.
BLOCK_SIZE = 5
FLOOR_TOLERANCE_DB = 0.01


@dataclass(frozen=True)
class DbRaster:
    """(2, rows, cols) sigma0 dB [VV, VH] in EPSG:4326, NaN = no data."""

    db: np.ndarray
    transform: Affine


@dataclass(frozen=True)
class PolarisationParity:
    polarisation: str
    valid_pixels: int
    median_abs_diff_db: float
    bias_db: float  # median of Scene − Chip
    block_median_abs_diff_db: float  # over BLOCK_SIZE² linear-power means; NaN if no full block
    scene_floor_fraction: float  # share of compared pixels at the Raw path's −50 dB floor
    chip_below_floor_fraction: float  # share of compared Chip pixels at or below −50 dB
    chip_min_db: float  # GEE does not floor at −50 dB the way the Raw path does

    @property
    def passed(self) -> bool:
        return self.median_abs_diff_db < MAX_MEDIAN_ABS_DIFF_DB


@dataclass(frozen=True)
class ChipParity:
    polarisations: tuple[PolarisationParity, ...]
    difference_db: np.ndarray  # (2, rows, cols) Scene − Chip on the Chip grid, NaN = no data

    @property
    def passed(self) -> bool:
        return all(pol.passed for pol in self.polarisations)


def compare_on_chip_grid(scene: DbRaster, chip: DbRaster) -> ChipParity:
    """Resample the Scene onto the Chip's grid and compare them pixel by pixel."""
    resampled = _resample_onto(scene, chip)
    return ChipParity(
        polarisations=tuple(
            _polarisation_parity(pol, scene_db, chip_db)
            for pol, scene_db, chip_db in zip(CHANNELS, resampled, chip.db, strict=True)
        ),
        difference_db=resampled - chip.db,
    )


def _resample_onto(source: DbRaster, target: DbRaster) -> np.ndarray:
    """`source` resampled bilinearly onto `target`'s pixels; NaN where it has no data.

    Exact only when the grids share pixel edges, as Raw path Scenes and GEE Chips do: on a
    sub-pixel offset, averaging in dB biases low and smears the −50 dB floor.
    """
    resampled = np.full(target.db.shape, np.nan, dtype=np.float32)
    crs = CRS.from_epsg(EXPECTED_EPSG)
    reproject(
        source.db.astype(np.float32),
        resampled,
        src_transform=source.transform,
        src_crs=crs,
        src_nodata=np.nan,
        dst_transform=target.transform,
        dst_crs=crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return resampled


def _polarisation_parity(
    polarisation: str, scene_db: np.ndarray, chip_db: np.ndarray
) -> PolarisationParity:
    compared = np.isfinite(scene_db) & np.isfinite(chip_db)
    if not compared.any():
        raise ValueError(f"{polarisation}: Scene and Chip share no valid pixel")
    difference = scene_db[compared] - chip_db[compared]
    block_difference = _finite(_block_mean_db(scene_db) - _block_mean_db(chip_db))
    return PolarisationParity(
        polarisation=polarisation,
        valid_pixels=int(compared.sum()),
        median_abs_diff_db=float(np.median(np.abs(difference))),
        bias_db=float(np.median(difference)),
        block_median_abs_diff_db=_median_or_nan(np.abs(block_difference)),
        scene_floor_fraction=_floor_fraction(scene_db[compared]),
        chip_below_floor_fraction=_floor_fraction(chip_db[compared]),
        chip_min_db=float(chip_db[compared].min()),
    )


def _block_mean_db(db: np.ndarray) -> np.ndarray:
    """dB of the linear-power mean of each full BLOCK_SIZE² block; NaN if any pixel has no data.

    Edge rows and columns that do not fill a block are dropped.
    """
    size = BLOCK_SIZE
    rows, cols = (side // size * size for side in db.shape)
    power = 10.0 ** (db[:rows, :cols].astype(np.float64) / 10.0)
    blocks = power.reshape(rows // size, size, cols // size, size).mean(axis=(1, 3))
    return 10.0 * np.log10(blocks)


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _floor_fraction(db: np.ndarray) -> float:
    return float((db <= DB_FLOOR + FLOOR_TOLERANCE_DB).mean())


def _median_or_nan(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else float("nan")
