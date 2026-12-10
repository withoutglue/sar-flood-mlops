"""Find Sentinel-1 GRD products on the Planetary Computer STAC API.

Two searches share the same rules:
- `find_source_products`: trace a Sen1Floods11 chip back to the GRD product it was cut from
  (same day, relative orbit and orbit direction).
- `find_first_product_after`: the first IW dual-pol (VV+VH) acquisition after a flood Activation,
  as model input for inference.

Adjacent frames of one pass overlap, so a frame containing the whole target wins over one that
only overlaps it. Near-real-time (NRT) products duplicate the standard archive slices of the
same pass, so an archive slice is preferred.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sarflood.data.chip_catalog import FloodEvent, StacChip

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
GRD_COLLECTION = "sentinel-1-grd"
SEARCH_LIMIT = 100
NEAR_REAL_TIME_PREFIX = "NRT"  # `s1:product_timeliness` values such as "NRT-3h"
MODEL_POLARIZATIONS = {"VV", "VH"}
MODEL_INSTRUMENT_MODE = "IW"
POST_ACTIVATION_WINDOW_DAYS = 12
STAC_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

StacSearch = Callable[[dict], list[dict]]  # STAC search parameters -> items as GeoJSON dicts


class ProductNotFoundError(LookupError):
    """No GRD product matches the date, orbit and footprint."""


@dataclass(frozen=True)
class SourceProductQuery:
    footprint: dict  # GeoJSON Polygon
    acquired: date
    relative_orbit: int
    orbit_state: str  # "ascending" | "descending", as in STAC `sat:orbit_state`


@dataclass(frozen=True)
class PostActivationQuery:
    footprint: dict  # GeoJSON Polygon
    after: datetime  # UTC
    window_days: int = POST_ACTIVATION_WINDOW_DAYS


@dataclass(frozen=True)
class ProductMatch:
    product_id: str
    platform: str
    start_datetime: str
    timeliness: str
    contains_target: bool

    @property
    def is_near_real_time(self) -> bool:
        return self.timeliness.startswith(NEAR_REAL_TIME_PREFIX)


def query_for_chip(chip: StacChip, event: FloodEvent) -> SourceProductQuery:
    return SourceProductQuery(
        footprint=chip.footprint,
        acquired=chip.acquired,
        relative_orbit=event.rel_orbit_num,
        orbit_state=event.orbit.lower(),
    )


def find_source_products(query: SourceProductQuery, search: StacSearch) -> list[ProductMatch]:
    on_orbit = [item for item in search(search_params(query)) if _is_on_orbit(item, query)]
    if not on_orbit:
        raise ProductNotFoundError(
            f"no {GRD_COLLECTION} product on {query.acquired}, relative orbit "
            f"{query.relative_orbit} ({query.orbit_state}) over the footprint"
        )
    matches = [_to_match(item, query.footprint) for item in on_orbit]
    return _prefer_archive_slices(_prefer_containing(matches))


def find_first_product_after(query: PostActivationQuery, search: StacSearch) -> ProductMatch:
    usable = [
        item for item in search(post_activation_search_params(query)) if _is_model_input(item)
    ]
    if not usable:
        raise ProductNotFoundError(
            f"no IW VV+VH {GRD_COLLECTION} product within {query.window_days} days "
            f"after {query.after:%Y-%m-%d} over the footprint"
        )
    matches = [_to_match(item, query.footprint) for item in usable]
    candidates = _prefer_archive_slices(_prefer_containing(matches))
    return min(candidates, key=lambda match: match.start_datetime)


def search_params(query: SourceProductQuery) -> dict:
    day = query.acquired.isoformat()
    return _grd_search(query.footprint, f"{day}T00:00:00Z/{day}T23:59:59Z")


def post_activation_search_params(query: PostActivationQuery) -> dict:
    end = query.after + timedelta(days=query.window_days)
    return _grd_search(
        query.footprint, f"{query.after:{STAC_TIME_FORMAT}}/{end:{STAC_TIME_FORMAT}}"
    )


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


def _grd_search(footprint: dict, datetime_range: str) -> dict:
    return {
        "collections": [GRD_COLLECTION],
        "datetime": datetime_range,
        "intersects": footprint,
        "limit": SEARCH_LIMIT,
    }


def _is_on_orbit(item: dict, query: SourceProductQuery) -> bool:
    properties = item["properties"]
    return (
        properties["sat:relative_orbit"] == query.relative_orbit
        and properties["sat:orbit_state"] == query.orbit_state
    )


def _is_model_input(item: dict) -> bool:
    properties = item["properties"]
    return (
        properties["sar:instrument_mode"] == MODEL_INSTRUMENT_MODE
        and set(properties["sar:polarizations"]) == MODEL_POLARIZATIONS
    )


def _prefer_containing(matches: list[ProductMatch]) -> list[ProductMatch]:
    return [match for match in matches if match.contains_target] or matches


def _prefer_archive_slices(matches: list[ProductMatch]) -> list[ProductMatch]:
    return [match for match in matches if not match.is_near_real_time] or matches


def _to_match(item: dict, target: dict) -> ProductMatch:
    properties = item["properties"]
    return ProductMatch(
        product_id=item["id"],
        platform=properties["platform"],
        start_datetime=properties["start_datetime"],
        timeliness=properties["s1:product_timeliness"],
        contains_target=polygon_contains(item["geometry"], target),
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
