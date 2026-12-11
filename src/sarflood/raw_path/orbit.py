"""Precise orbit state vectors (POEORB) for a Product, from ESA's STEP archive.

STEP is the public, unauthenticated archive SNAP uses. Files sit in one folder per platform and
month of validity start, `<platform>/<YYYY>/<MM>/<name>.EOF.zip`; each is valid from 22:59:42
the day before to 00:59:42 the day after. ESA reprocessed the archive in 2021, so one window
can have several files: the latest generation wins.

sarsen fits a degree-5 polynomial to the state vectors, which only works over minutes, so the
26 h file is cut to the Product's time span plus a margin. A Product without a covering POEORB
raises `PreciseOrbitNotFoundError`: the annotation's own (downlink) orbit is never a fallback.
"""

import io
import re
import urllib.error
import xml.etree.ElementTree as ElementTree
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from sarflood.ingest.http import get_bytes

POEORB_ARCHIVE_URL = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB"
CROP_MARGIN = timedelta(seconds=60)
MIN_STATE_VECTORS = 6  # a degree-5 polynomial fit needs at least 6 points
PRODUCT_ID = re.compile(
    r"^(?P<platform>S1[A-D])_\w{2}_\w{4}_\w{4}_(?P<start>\d{8}T\d{6})_(?P<stop>\d{8}T\d{6})_"
)
POEORB_NAME = re.compile(
    r"(?P<name>(?P<platform>S1[A-D])_OPER_AUX_POEORB_OPOD_(?P<generated>\d{8}T\d{6})"
    r"_V(?P<valid_from>\d{8}T\d{6})_(?P<valid_to>\d{8}T\d{6})\.EOF)\.zip"
)
TIME_FORMAT = "%Y%m%dT%H%M%S"


class PreciseOrbitNotFoundError(LookupError):
    """No POEORB covers the Product, so it cannot go through the Raw path."""


@dataclass(frozen=True)
class StateVectors:
    times: np.ndarray  # datetime64[ns], UTC
    positions: np.ndarray  # (n, 3) metres, Earth-fixed
    source: str  # POEORB file name, recorded in the Scene's metadata


@dataclass(frozen=True)
class ProductTiming:
    product_id: str
    platform: str
    start: datetime
    stop: datetime


def fetch_precise_orbit(
    product_id: str, fetch_bytes: Callable[[str], bytes] = get_bytes
) -> StateVectors:
    product = product_timing(product_id)
    candidates = {
        name: url
        for month_url in month_urls(product)
        for name, url in listing(fetch_bytes, month_url)
    }
    name = latest_covering(candidates, product)
    eof = read_eof(fetch_bytes(candidates[name]), name)
    return crop(parse_eof(eof, source=name), product)


def product_timing(product_id: str) -> ProductTiming:
    match = PRODUCT_ID.match(product_id)
    if not match:
        raise ValueError(f"not a Sentinel-1 product ID: {product_id}")
    return ProductTiming(
        product_id=product_id,
        platform=match["platform"],
        start=parse_time(match["start"]),
        stop=parse_time(match["stop"]),
    )


def month_urls(product: ProductTiming) -> list[str]:
    """Validity starts the day before, so a Product early on the 1st is in last month's folder."""
    months = dict.fromkeys(
        f"{day:%Y/%m}" for day in (product.start - timedelta(days=1), product.start)
    )
    return [f"{POEORB_ARCHIVE_URL}/{product.platform}/{month}/" for month in months]


def listing(fetch_bytes: Callable[[str], bytes], month_url: str) -> list[tuple[str, str]]:
    """(EOF name, zip URL) pairs in one month folder; a folder that does not exist is empty."""
    try:
        html = fetch_bytes(month_url).decode()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return []
        raise
    return [(match["name"], f"{month_url}{match[0]}") for match in POEORB_NAME.finditer(html)]


def latest_covering(candidates: dict[str, str], product: ProductTiming) -> str:
    covering = [
        match
        for match in map(POEORB_NAME.fullmatch, (f"{name}.zip" for name in candidates))
        if match
        and match["platform"] == product.platform
        and parse_time(match["valid_from"]) <= product.start - CROP_MARGIN
        and product.stop + CROP_MARGIN <= parse_time(match["valid_to"])
    ]
    if not covering:
        raise PreciseOrbitNotFoundError(
            f"{product.product_id}: no POEORB in {POEORB_ARCHIVE_URL} covers "
            f"{product.start:%Y-%m-%dT%H:%M:%S}–{product.stop:%H:%M:%S} UTC"
        )
    return max(covering, key=lambda match: match["generated"])["name"]


def read_eof(zip_bytes: bytes, name: str) -> bytes:
    """STEP zips hold the EOF at the top level and again under a server path; read the first."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        members = [member for member in archive.namelist() if member.endswith(name)]
        if not members:
            raise PreciseOrbitNotFoundError(f"{name}.zip holds no {name}: {archive.namelist()}")
        return archive.read(members[0])


def parse_eof(eof: bytes, source: str) -> StateVectors:
    osvs = ElementTree.fromstring(eof).iter("OSV")
    rows = [
        (osv.findtext("UTC").removeprefix("UTC="), [float(osv.findtext(axis)) for axis in "XYZ"])
        for osv in osvs
    ]
    times = np.array([np.datetime64(time, "ns") for time, _ in rows])
    positions = np.array([position for _, position in rows], dtype=np.float64)
    return StateVectors(times=times, positions=positions, source=source)


def crop(orbit: StateVectors, product: ProductTiming) -> StateVectors:
    first = np.datetime64((product.start - CROP_MARGIN).replace(tzinfo=None), "ns")
    last = np.datetime64((product.stop + CROP_MARGIN).replace(tzinfo=None), "ns")
    keep = (orbit.times >= first) & (orbit.times <= last)
    if keep.sum() < MIN_STATE_VECTORS:
        raise PreciseOrbitNotFoundError(
            f"{product.product_id}: {orbit.source} has {keep.sum()} state vectors within "
            f"{CROP_MARGIN} of the Product, need {MIN_STATE_VECTORS}"
        )
    return StateVectors(orbit.times[keep], orbit.positions[keep], orbit.source)


def parse_time(compact: str) -> datetime:
    return datetime.strptime(compact, TIME_FORMAT).replace(tzinfo=UTC)
