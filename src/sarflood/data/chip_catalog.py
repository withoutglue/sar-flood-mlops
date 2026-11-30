"""One catalog row per Sen1Floods11 hand-labelled chip.

Joins the official split CSVs, the per-chip STAC items (acquisition date, footprint) and the
event metadata (orbit), and refuses to produce a catalog that is inconsistent.
"""

import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path

from sarflood.ingest.sen1floods11 import EXPECTED_CHIP_COUNT

SPLITS_DIR = Path("splits/flood_handlabeled")
STAC_ITEMS_DIR = Path("catalog/sen1floods11_hand_labeled_source")
EVENTS_FILE = Path("Sen1Floods11_Metadata.geojson")
HAND_LABELED_DIR = Path("data/flood_events/HandLabeled")

S1_SUFFIX = "_S1Hand.tif"
LABEL_SUFFIX = "_LabelHand.tif"
EVENT_DATE_FORMAT = "%Y/%m/%d"

# Chip-name prefix → `location` in the event metadata, where the two disagree.
EVENT_LOCATION_ALIASES = {"Mekong": "Cambodia"}


class Split(StrEnum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"
    BOLIVIA = "bolivia"

    @property
    def csv_name(self) -> str:
        return f"flood_{self}_data.csv"


class ChipCatalogError(ValueError):
    """The source files disagree with each other or with the expected dataset shape."""


@dataclass(frozen=True)
class SplitEntry:
    chip_id: str
    split: Split
    s1_path: Path
    label_path: Path


@dataclass(frozen=True)
class FloodEvent:
    event_id: int
    location: str
    iso_cc: str
    s1_date: date
    orbit: str
    rel_orbit_num: int


@dataclass(frozen=True)
class StacChip:
    chip_id: str
    acquired: date
    footprint_wkt: str
    footprint: dict  # GeoJSON Polygon, for STAC spatial search


@dataclass(frozen=True)
class ChipRecord:
    chip_id: str
    location: str
    iso_cc: str
    event_id: int
    s1_date: date
    orbit: str
    rel_orbit_num: int
    split: str
    is_bolivia: bool
    footprint_wkt: str
    s1_path: str
    label_path: str


def build_chip_records(root: Path, expected_count: int = EXPECTED_CHIP_COUNT) -> list[ChipRecord]:
    events = read_events(root / EVENTS_FILE)
    records = [
        combine(entry, read_stac_chip(root, entry.chip_id), event_for(entry.chip_id, events))
        for entry in read_split_entries(root)
    ]
    _require_count(records, expected_count)
    return records


def read_split_entries(root: Path) -> list[SplitEntry]:
    entries = [
        entry
        for split in Split
        for entry in parse_split_csv((root / SPLITS_DIR / split.csv_name).read_text(), split, root)
    ]
    _require_unique_chips(entries)
    return entries


def read_events(path: Path) -> dict[str, FloodEvent]:
    return parse_events(json.loads(path.read_text()))


def read_stac_chip(root: Path, chip_id: str) -> StacChip:
    path = root / STAC_ITEMS_DIR / chip_id / f"{chip_id}.json"
    try:
        return parse_stac_item(json.loads(path.read_text()))
    except FileNotFoundError as missing:
        raise ChipCatalogError(f"{chip_id}: no STAC item at {path}") from missing


def combine(entry: SplitEntry, stac: StacChip, event: FloodEvent) -> ChipRecord:
    if stac.acquired != event.s1_date:
        raise ChipCatalogError(
            f"{entry.chip_id}: acquired {stac.acquired}, "
            f"but event {event.event_id} is {event.s1_date}"
        )
    return ChipRecord(
        chip_id=entry.chip_id,
        location=chip_location(entry.chip_id),
        iso_cc=event.iso_cc,
        event_id=event.event_id,
        s1_date=event.s1_date,
        orbit=event.orbit,
        rel_orbit_num=event.rel_orbit_num,
        split=str(entry.split),
        is_bolivia=entry.split is Split.BOLIVIA,
        footprint_wkt=stac.footprint_wkt,
        s1_path=str(entry.s1_path),
        label_path=str(entry.label_path),
    )


def parse_split_csv(text: str, split: Split, root: Path) -> list[SplitEntry]:
    return [_to_split_entry(line, split, root) for line in text.splitlines() if line.strip()]


def parse_events(geojson: dict) -> dict[str, FloodEvent]:
    events = (_to_flood_event(feature["properties"]) for feature in geojson["features"])
    return {event.location: event for event in events}


def parse_stac_item(item: dict) -> StacChip:
    return StacChip(
        chip_id=item["id"],
        acquired=date.fromisoformat(item["properties"]["datetime"][:10]),
        footprint_wkt=_simple_polygon_wkt(item["id"], item["geometry"]),
        footprint=item["geometry"],
    )


def event_for(chip_id: str, events: dict[str, FloodEvent]) -> FloodEvent:
    location = chip_location(chip_id)
    try:
        return events[EVENT_LOCATION_ALIASES.get(location, location)]
    except KeyError:
        raise ChipCatalogError(f"{chip_id}: no flood event for location {location!r}") from None


def chip_location(chip_id: str) -> str:
    return chip_id.rsplit("_", 1)[0]


def _to_split_entry(line: str, split: Split, root: Path) -> SplitEntry:
    s1_file, label_file = (name.strip() for name in line.split(","))
    chip_id = s1_file.removesuffix(S1_SUFFIX)
    if label_file != chip_id + LABEL_SUFFIX:
        raise ChipCatalogError(f"{chip_id}: split line pairs it with {label_file}")
    return SplitEntry(
        chip_id=chip_id,
        split=split,
        s1_path=root / HAND_LABELED_DIR / "S1Hand" / s1_file,
        label_path=root / HAND_LABELED_DIR / "LabelHand" / label_file,
    )


def _to_flood_event(properties: dict) -> FloodEvent:
    return FloodEvent(
        event_id=int(properties["ID"]),
        location=properties["location"],
        iso_cc=properties["ISO_CC"],
        s1_date=datetime.strptime(properties["s1_date"], EVENT_DATE_FORMAT).date(),
        orbit=properties["orbit"],
        rel_orbit_num=int(properties["rel_orbit_num"]),
    )


def _simple_polygon_wkt(chip_id: str, geometry: dict) -> str:
    if geometry["type"] != "Polygon" or len(geometry["coordinates"]) != 1:
        raise ChipCatalogError(f"{chip_id}: footprint is not a single-ring Polygon")
    (ring,) = geometry["coordinates"]
    return "POLYGON ((" + ", ".join(f"{x} {y}" for x, y in ring) + "))"


def _require_unique_chips(entries: list[SplitEntry]) -> None:
    repeated = sorted(chip for chip, n in Counter(e.chip_id for e in entries).items() if n > 1)
    if repeated:
        raise ChipCatalogError(f"chips listed in more than one split: {', '.join(repeated)}")


def _require_count(records: list[ChipRecord], expected_count: int) -> None:
    if len(records) != expected_count:
        raise ChipCatalogError(f"expected {expected_count} chips, found {len(records)}")
