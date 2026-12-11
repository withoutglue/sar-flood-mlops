"""The Scene grid: EPSG:4326 at the Chips' 10 m degree spacing, snapped to whole pixels.

sarsen geocodes onto the DEM's grid, so the DEM is resampled onto this grid first. Edges are
whole multiples of the pixel size from (0°, 0°), so every Raw path Scene shares pixel edges with
the others and with GEE exports at the same scale.
"""

import math
import re
from dataclasses import dataclass

import numpy as np
from affine import Affine

from sarflood.scene import PIXEL_SIZE_DEG


@dataclass(frozen=True)
class BoundingBox:
    """Longitude/latitude box in degrees (EPSG:4326)."""

    west: float
    south: float
    east: float
    north: float

    def __post_init__(self):
        if not (self.west < self.east and self.south < self.north):
            raise ValueError(f"need west < east and south < north, got {self}")

    def buffered(self, margin_deg: float) -> "BoundingBox":
        return BoundingBox(
            self.west - margin_deg,
            self.south - margin_deg,
            self.east + margin_deg,
            self.north + margin_deg,
        )


NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def footprint_box(polygon_wkt: str) -> BoundingBox:
    """Bounding box of a lon/lat WKT polygon, such as a Chip footprint in the parity config."""
    numbers = [float(number) for number in NUMBER.findall(polygon_wkt)]
    lons, lats = numbers[0::2], numbers[1::2]
    return BoundingBox(min(lons), min(lats), max(lons), max(lats))


@dataclass(frozen=True)
class SceneGrid:
    transform: Affine
    width: int
    height: int

    def pixel_centre_lons(self) -> np.ndarray:
        return self.transform.c + (np.arange(self.width) + 0.5) * self.transform.a

    def pixel_centre_lats(self) -> np.ndarray:
        return self.transform.f + (np.arange(self.height) + 0.5) * self.transform.e


def scene_grid(box: BoundingBox) -> SceneGrid:
    """The smallest snapped grid that covers `box`."""
    first_col = math.floor(box.west / PIXEL_SIZE_DEG)
    last_col = math.ceil(box.east / PIXEL_SIZE_DEG)
    first_row = math.floor(box.south / PIXEL_SIZE_DEG)
    last_row = math.ceil(box.north / PIXEL_SIZE_DEG)
    transform = Affine(PIXEL_SIZE_DEG, 0, first_col * PIXEL_SIZE_DEG,
                       0, -PIXEL_SIZE_DEG, last_row * PIXEL_SIZE_DEG)  # fmt: skip
    return SceneGrid(transform, width=last_col - first_col, height=last_row - first_row)
