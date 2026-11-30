"""Find Sentinel-1 GRD products on the Planetary Computer STAC API.

Used to trace a Sen1Floods11 chip back to the GRD product it was cut from: same day, same
relative orbit and orbit direction, footprint intersecting the chip. Adjacent frames of one
pass overlap, so the frame that contains the whole chip wins; if none does, the chip straddles
a frame boundary and every overlapping frame is returned. Near-real-time (NRT) products
duplicate the standard archive slices of the same pass, so an archive slice is preferred.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from sarflood.data.chip_catalog import FloodEvent, StacChip

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
GRD_COLLECTION = "sentinel-1-grd"
SEARCH_LIMIT = 50
NEAR_REAL_TIME_PREFIX = "NRT"  # `s1:product_timeliness` values such as "NRT-3h"

StacSearch = Callable[[dict], list[dict]]  # STAC search parameters -> items as GeoJSON dicts


class SceneNotFoundError(LookupError):
    """No GRD product matches the date, orbit and footprint."""


@dataclass(frozen=True)
class SceneQuery:
    footprint: dict  # GeoJSON Polygon
    acquired: date
    relative_orbit: int
    orbit_state: str  # "ascending" | "descending", as in STAC `sat:orbit_state`


@dataclass(frozen=True)
class SceneMatch:
    product_id: str
    platform: str
    start_datetime: str
    timeliness: str
    contains_chip: bool

    @property
    def is_near_real_time(self) -> bool:
        return self.timeliness.startswith(NEAR_REAL_TIME_PREFIX)


def query_for_chip(chip: StacChip, event: FloodEvent) -> SceneQuery:
    return SceneQuery(
        footprint=chip.footprint,
        acquired=chip.acquired,
        relative_orbit=event.rel_orbit_num,
        orbit_state=event.orbit.lower(),
    )


def find_source_scenes(query: SceneQuery, search: StacSearch) -> list[SceneMatch]:
    on_orbit = [item for item in search(search_params(query)) if _is_on_orbit(item, query)]
    if not on_orbit:
        raise SceneNotFoundError(
            f"no {GRD_COLLECTION} product on {query.acquired}, relative orbit "
            f"{query.relative_orbit} ({query.orbit_state}) over the footprint"
        )
    matches = [_to_match(item, query.footprint) for item in on_orbit]
    return _prefer_archive_slices(_prefer_containing(matches))


def search_params(query: SceneQuery) -> dict:
    day = query.acquired.isoformat()
    return {
        "collections": [GRD_COLLECTION],
        "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z",
        "intersects": query.footprint,
        "limit": SEARCH_LIMIT,
    }


def planetary_computer_search(params: dict) -> list[dict]:
    from pystac_client import Client  # local import: Databricks jobs import this module without it

    return Client.open(PC_STAC_URL).search(**params).item_collection_as_dict()["features"]


def polygon_contains(outer: dict, inner: dict) -> bool:
    """True if every vertex of `inner` lies inside one part of `outer` (holes ignored).

    Vertex containment is exact for convex outer rings, which S1 frame footprints are.
    """
    (inner_ring,) = inner["coordinates"]
    return any(
        all(_point_in_ring(point, outer_ring) for point in inner_ring)
        for outer_ring in _outer_rings(outer)
    )


def _is_on_orbit(item: dict, query: SceneQuery) -> bool:
    properties = item["properties"]
    return (
        properties["sat:relative_orbit"] == query.relative_orbit
        and properties["sat:orbit_state"] == query.orbit_state
    )


def _prefer_containing(matches: list[SceneMatch]) -> list[SceneMatch]:
    return [match for match in matches if match.contains_chip] or matches


def _prefer_archive_slices(matches: list[SceneMatch]) -> list[SceneMatch]:
    return [match for match in matches if not match.is_near_real_time] or matches


def _to_match(item: dict, chip_footprint: dict) -> SceneMatch:
    properties = item["properties"]
    return SceneMatch(
        product_id=item["id"],
        platform=properties["platform"],
        start_datetime=properties["start_datetime"],
        timeliness=properties["s1:product_timeliness"],
        contains_chip=polygon_contains(item["geometry"], chip_footprint),
    )


def _outer_rings(geometry: dict) -> list[list]:
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"][0]]
    return [polygon[0] for polygon in geometry["coordinates"]]


def _point_in_ring(point: list[float], ring: list[list[float]]) -> bool:
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
        crosses_ray = (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses_ray
    return inside
