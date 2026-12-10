"""Copernicus EMS Rapid Mapping flood activations, from the public dashboard API.

`max_extent` is the activation-level flood extent statistic EMS reports; it ranks Activations by
size. The API rejects bursts of parallel requests (502), so details are fetched one by one.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from sarflood.ingest.http import get_json

API_BASE = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api"
ACTIVATIONS_INFO_URL = f"{API_BASE}/public-activations-info/"
ACTIVATION_URL = f"{API_BASE}/public-activations/"
PAGE_SIZE = 100
FLOOD_CATEGORY = "Flood"
# POLYGON ((outline), (hole), ...): captures the outline, allows any number of holes.
POLYGON_WKT = re.compile(
    r"^\s*POLYGON\s*\(\((?P<outline>[^()]*)\)(?:\s*,\s*\([^()]*\))*\)\s*$", re.IGNORECASE
)

FetchJson = Callable[[str], dict]


class UnsupportedGeometryError(ValueError):
    """An AOI extent is not a WKT POLYGON."""


@dataclass(frozen=True)
class Aoi:
    name: str
    number: int
    footprint: dict  # GeoJSON Polygon


@dataclass(frozen=True)
class FloodActivation:
    code: str
    name: str
    countries: list[str]
    event_time: datetime
    max_extent: float
    aois: list[Aoi]  # largest first


def list_flood_activations(since: date, fetch_json: FetchJson = get_json) -> list[FloodActivation]:
    codes = [info["code"] for info in _activation_infos(fetch_json) if _is_flood_since(info, since)]
    return [parse_activation(_activation_detail(code, fetch_json)) for code in codes]


def largest_activations(activations: list[FloodActivation], count: int) -> list[FloodActivation]:
    return sorted(activations, key=lambda activation: activation.max_extent, reverse=True)[:count]


def parse_activation(detail: dict) -> FloodActivation:
    aois = [_to_aoi(aoi) for aoi in detail["aois"]]
    return FloodActivation(
        code=detail["code"],
        name=detail["name"].strip(),
        countries=[country["name"] for country in detail["countries"]],
        event_time=datetime.fromisoformat(detail["eventTime"]),
        max_extent=_number_or_zero((detail.get("stats") or {}).get("max_extent")),
        aois=sorted(aois, key=lambda aoi: _ring_area(aoi.footprint), reverse=True),
    )


def polygon_from_wkt(wkt: str) -> dict:
    """GeoJSON Polygon of the outline only: holes do not matter when searching for Products."""
    match = POLYGON_WKT.match(wkt)
    if not match:
        raise UnsupportedGeometryError(f"expected a POLYGON, got {wkt[:40]!r}")
    ring = [[float(value) for value in pair.split()] for pair in match["outline"].split(",")]
    return {"type": "Polygon", "coordinates": [ring]}


def _activation_infos(fetch_json: FetchJson) -> list[dict]:
    infos: list[dict] = []
    url = f"{ACTIVATIONS_INFO_URL}?limit={PAGE_SIZE}"
    while url:
        page = fetch_json(url)
        infos.extend(page["results"])
        url = page["next"]
    return infos


def _activation_detail(code: str, fetch_json: FetchJson) -> dict:
    (detail,) = fetch_json(f"{ACTIVATION_URL}?code={code}")["results"]
    return detail


def _is_flood_since(info: dict, since: date) -> bool:
    return (
        info["category"] == FLOOD_CATEGORY
        and datetime.fromisoformat(info["eventTime"]).date() >= since
    )


def _to_aoi(aoi: dict) -> Aoi:
    return Aoi(
        name=aoi["name"], number=int(aoi["number"]), footprint=polygon_from_wkt(aoi["extent"])
    )


def _number_or_zero(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _ring_area(polygon: dict) -> float:
    """Planar shoelace area in square degrees: only used to rank AOIs of one event."""
    ring = polygon["coordinates"][0]
    twice_area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False))
    return abs(twice_area) / 2
