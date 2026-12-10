"""The Chip path: sigma0-dB backscatter (VV, VH) to model input in [0, 1].

The input is already in dB, so there is no calibration and no `log10`. Training (Patches)
and inference (Tiles) both go through `apply_chip_path`, so the model sees the same values.
"""

from dataclasses import asdict, dataclass

import numpy as np

CHANNELS = ("vv", "vh")
LABEL_NO_DATA = -1  # Sen1Floods11 "not labelled"; kept as the ignore value in loss and metrics
LABEL_WATER = 1

DbRange = tuple[float, float]


@dataclass(frozen=True)
class ChipRasters:
    s1_db: np.ndarray  # (2, rows, cols) float32 sigma0 dB, NaN = no data
    label: np.ndarray  # (rows, cols) int16 Water mask: 1 water, 0 dry, -1 not labelled
    permanent_water: np.ndarray  # (rows, cols) JRC permanent water, 1 = water


@dataclass(frozen=True)
class Window:
    row_off: int
    col_off: int
    size: int

    @property
    def slices(self) -> tuple[slice, slice]:
        return (
            slice(self.row_off, self.row_off + self.size),
            slice(self.col_off, self.col_off + self.size),
        )


@dataclass(frozen=True)
class Patch:
    """One Patch after the Chip path. Fractions are shares of the Patch area."""

    row_off: int
    col_off: int
    image: np.ndarray  # (2, size, size) float32 in [0, 1]
    label: np.ndarray  # (size, size) int16, -1 = ignore
    valid_fraction: float
    water_fraction: float
    permanent_water_fraction: float


@dataclass(frozen=True)
class ChipPathConfig:
    vv_clip_db: DbRange
    vh_clip_db: DbRange

    def __post_init__(self) -> None:
        for name, (low, high) in asdict(self).items():
            if not low < high:
                raise ValueError(f"{name}: minimum {low} must be below maximum {high}")

    @property
    def clip_ranges(self) -> tuple[DbRange, DbRange]:
        return self.vv_clip_db, self.vh_clip_db


def apply_chip_path(db: np.ndarray, config: ChipPathConfig) -> tuple[np.ndarray, np.ndarray]:
    """Mask, clip and scale a (2, rows, cols) dB array.

    Returns the float32 image and a (rows, cols) mask that is False where any channel had no
    data. Masked pixels are 0 in every channel.
    """
    if db.shape[0] != len(CHANNELS):
        raise ValueError(f"expected {len(CHANNELS)} channels (VV, VH), got {db.shape[0]}")
    valid = np.isfinite(db).all(axis=0)
    image = np.stack(
        [_scale(band, *clip) for band, clip in zip(db, config.clip_ranges, strict=True)]
    )
    return np.where(valid, image, 0.0).astype(np.float32), valid


def cut_patches(chip: ChipRasters, config: ChipPathConfig, patch_size: int) -> list[Patch]:
    """Run the Chip path on a Chip and cut it into non-overlapping square Patches, row by row.

    A pixel without backscatter gets the ignore label, so loss and metrics skip it.
    """
    image, valid = apply_chip_path(chip.s1_db, config)
    label = np.where(valid, chip.label, LABEL_NO_DATA).astype(np.int16)
    return [
        _patch(image, label, chip.permanent_water, window)
        for window in _grid(label.shape, patch_size)
    ]


def _scale(band: np.ndarray, low: float, high: float) -> np.ndarray:
    return (np.clip(band, low, high) - low) / (high - low)


def _grid(shape: tuple[int, int], patch_size: int) -> list[Window]:
    if any(side % patch_size for side in shape):
        raise ValueError(f"patch size {patch_size} does not divide chip shape {shape}")
    rows, cols = shape
    return [
        Window(r, c, patch_size)
        for r in range(0, rows, patch_size)
        for c in range(0, cols, patch_size)
    ]


def _patch(
    image: np.ndarray, label: np.ndarray, permanent_water: np.ndarray, window: Window
) -> Patch:
    pixels = window.slices
    patch_label = label[pixels]
    return Patch(
        row_off=window.row_off,
        col_off=window.col_off,
        image=image[(slice(None), *pixels)],
        label=patch_label,
        valid_fraction=float((patch_label != LABEL_NO_DATA).mean()),
        water_fraction=float((patch_label == LABEL_WATER).mean()),
        permanent_water_fraction=float((permanent_water[pixels] == LABEL_WATER).mean()),
    )
