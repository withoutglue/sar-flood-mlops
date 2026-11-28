"""Per-chip raster sanity checks for the Sen1Floods11 hand-labelled subset.

A failing chip is recorded, not raised: downstream steps filter on `failed_checks`.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import rasterio

EXPECTED_CRS = "EPSG:4326"
EXPECTED_SHAPE = (512, 512)
S1_BANDS = 2  # VV, VH
LABEL_BANDS = 1
LABEL_NO_DATA = -1
LABEL_VALUES = frozenset({LABEL_NO_DATA, 0, 1})
SANE_DB_RANGE = (-50.0, 10.0)
DB_PERCENTILES = (5, 95)


class Check(StrEnum):
    FILES_EXIST = "files_exist"
    CRS = "crs"
    SHAPE = "shape"
    BANDS = "bands"
    LABEL_VALUES = "label_values"
    DB_RANGE = "db_range"


@dataclass(frozen=True)
class ChipFiles:
    chip_id: str
    s1_path: Path
    label_path: Path

    def exist(self) -> bool:
        return self.s1_path.is_file() and self.label_path.is_file()


@dataclass(frozen=True)
class Raster:
    crs: str
    pixels: np.ndarray  # (bands, rows, cols)

    @property
    def band_count(self) -> int:
        return self.pixels.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        return self.pixels.shape[1:]


@dataclass(frozen=True)
class ChipCheckResult:
    chip_id: str
    failed_checks: list[str]
    valid_fraction: float
    db_p5: float | None
    db_p95: float | None


def check_chip(files: ChipFiles) -> ChipCheckResult:
    if not files.exist():
        return _every_check_failed(files.chip_id)
    s1, label = read_raster(files.s1_path), read_raster(files.label_path)
    db_p5, db_p95 = db_percentiles(s1)
    return ChipCheckResult(
        chip_id=files.chip_id,
        failed_checks=failed_checks(s1, label),
        valid_fraction=valid_fraction(s1, label),
        db_p5=db_p5,
        db_p95=db_p95,
    )


def read_raster(path: Path) -> Raster:
    with rasterio.open(path) as dataset:
        crs = dataset.crs.to_string() if dataset.crs else ""
        return Raster(crs=crs, pixels=dataset.read())


def failed_checks(s1: Raster, label: Raster) -> list[Check]:
    passed = {
        Check.CRS: s1.crs == label.crs == EXPECTED_CRS,
        Check.SHAPE: s1.shape == label.shape == EXPECTED_SHAPE,
        Check.BANDS: (s1.band_count, label.band_count) == (S1_BANDS, LABEL_BANDS),
        Check.LABEL_VALUES: _has_only_label_values(label),
        Check.DB_RANGE: _is_sane_db(s1),
    }
    return [check for check, ok in passed.items() if not ok]


def valid_fraction(s1: Raster, label: Raster) -> float:
    if s1.shape != label.shape:
        return 0.0
    has_backscatter = np.isfinite(s1.pixels).all(axis=0)
    is_labelled = label.pixels[0] != LABEL_NO_DATA
    return float((has_backscatter & is_labelled).mean())


def db_percentiles(s1: Raster) -> tuple[float | None, float | None]:
    finite = s1.pixels[np.isfinite(s1.pixels)]
    if finite.size == 0:
        return None, None
    low, high = np.percentile(finite, DB_PERCENTILES)
    return float(low), float(high)


def _has_only_label_values(label: Raster) -> bool:
    return set(np.unique(label.pixels).tolist()) <= LABEL_VALUES


def _is_sane_db(s1: Raster) -> bool:
    low, high = db_percentiles(s1)
    if low is None:
        return False
    return SANE_DB_RANGE[0] <= low and high <= SANE_DB_RANGE[1]


def _every_check_failed(chip_id: str) -> ChipCheckResult:
    return ChipCheckResult(
        chip_id=chip_id, failed_checks=list(Check), valid_fraction=0.0, db_p5=None, db_p95=None
    )
