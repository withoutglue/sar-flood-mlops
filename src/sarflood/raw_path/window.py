"""The window of a Product's image (lines × pixels) that a Scene box needs.

Only this window is calibrated and denoised, so a Scene the size of a Chip footprint costs
megabytes, not the gigabytes of a whole Product. The window is found on the annotation's GCP
grid (about 10 × 21 points per Product): the GCPs inside the box, or the one nearest its centre
when the box falls between GCPs, plus two GCP rows and columns on every side. Two cells of
slack cover the sheared grid and the terrain displacement of the geocoding.
"""

from dataclasses import dataclass

import numpy as np

from sarflood.raw_path.grid import BoundingBox

SLACK_CELLS = 2


@dataclass(frozen=True)
class GcpGrid:
    lines: np.ndarray  # (rows,) image line of each GCP row
    pixels: np.ndarray  # (cols,) image pixel of each GCP column
    latitude: np.ndarray  # (rows, cols)
    longitude: np.ndarray  # (rows, cols)


def clip_to_footprint(gcps: GcpGrid, box: BoundingBox) -> BoundingBox:
    """`box` cut to the lon/lat extent of the Product's GCPs.

    An EMS AOI can reach past the Product's frame; without the cut the Scene would carry a
    border of no data. The extent is a bounding box of a tilted swath, so the Scene's corners
    can still be no data.
    """
    west = max(box.west, float(gcps.longitude.min()))
    east = min(box.east, float(gcps.longitude.max()))
    south = max(box.south, float(gcps.latitude.min()))
    north = min(box.north, float(gcps.latitude.max()))
    if not (west < east and south < north):
        raise ValueError(f"{box} is outside the Product's GCP footprint")
    return BoundingBox(west, south, east, north)


def measurement_window(gcps: GcpGrid, box: BoundingBox) -> tuple[slice, slice]:
    """Line and pixel slices of the image that cover `box`."""
    if not _overlaps(gcps, box):
        raise ValueError(f"{box} is outside the Product's GCP footprint")
    rows, cols = _anchor_gcps(gcps, box)
    return (
        _index_slice(gcps.lines, rows.min(), rows.max()),
        _index_slice(gcps.pixels, cols.min(), cols.max()),
    )


def _overlaps(gcps: GcpGrid, box: BoundingBox) -> bool:
    return (
        box.west <= gcps.longitude.max()
        and gcps.longitude.min() <= box.east
        and box.south <= gcps.latitude.max()
        and gcps.latitude.min() <= box.north
    )


def _anchor_gcps(gcps: GcpGrid, box: BoundingBox) -> tuple[np.ndarray, np.ndarray]:
    inside = (
        (gcps.longitude >= box.west)
        & (gcps.longitude <= box.east)
        & (gcps.latitude >= box.south)
        & (gcps.latitude <= box.north)
    )
    if inside.any():
        return np.nonzero(inside)
    centre_lon, centre_lat = (box.west + box.east) / 2, (box.south + box.north) / 2
    distance = np.hypot(gcps.longitude - centre_lon, gcps.latitude - centre_lat)
    row, col = np.unravel_index(np.argmin(distance), distance.shape)
    return np.array([row]), np.array([col])


def _index_slice(gcp_positions: np.ndarray, first: int, last: int) -> slice:
    first = max(first - SLACK_CELLS, 0)
    last = min(last + SLACK_CELLS, len(gcp_positions) - 1)
    return slice(int(gcp_positions[first]), int(gcp_positions[last]) + 1)
