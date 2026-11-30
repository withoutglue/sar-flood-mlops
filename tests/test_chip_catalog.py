import json
from datetime import date
from pathlib import Path

import pytest

from sarflood.data.chip_catalog import (
    EVENTS_FILE,
    HAND_LABELED_DIR,
    SPLITS_DIR,
    STAC_ITEMS_DIR,
    ChipCatalogError,
    Split,
    build_chip_records,
    event_for,
    parse_events,
    parse_split_csv,
    parse_stac_item,
)

SQUARE = [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
SQUARE_WKT = "POLYGON ((0.0 0.0, 1.0 0.0, 1.0 1.0, 0.0 1.0, 0.0 0.0))"


def event_feature(location: str, event_id: int, s1_date: str) -> dict:
    return {
        "type": "Feature",
        "properties": {
            "ID": event_id,
            "location": location,
            "ISO_CC": location[:3].upper(),
            "s1_date": s1_date,
            "orbit": "ASCENDING",
            "rel_orbit_num": 26.0,
        },
        "geometry": None,
    }


def stac_item(chip_id: str, acquired: str, coordinates=SQUARE, geometry_type="Polygon") -> dict:
    return {
        "id": chip_id,
        "properties": {"datetime": f"{acquired}T00:00:00Z"},
        "geometry": {"type": geometry_type, "coordinates": coordinates},
    }


def split_line(chip_id: str) -> str:
    return f"{chip_id}_S1Hand.tif,{chip_id}_LabelHand.tif"


class FakeDataset:
    """Writes a miniature Sen1Floods11 layout under a temporary root."""

    def __init__(self, root: Path):
        self.root = root
        self._events: list[dict] = []
        self._splits: dict[Split, list[str]] = {split: [] for split in Split}
        self.add_event("Bolivia", 1, "2018/02/15")
        self.add_event("Cambodia", 4, "2018/08/05")

    def add_event(self, location: str, event_id: int, s1_date: str) -> None:
        self._events.append(event_feature(location, event_id, s1_date))

    def add_chip(self, chip_id: str, split: Split, acquired: str) -> None:
        self._splits[split].append(split_line(chip_id))
        self.write_stac_item(stac_item(chip_id, acquired))

    def add_split_line(self, split: Split, line: str) -> None:
        self._splits[split].append(line)

    def write_stac_item(self, item: dict) -> None:
        path = self.root / STAC_ITEMS_DIR / item["id"] / f"{item['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(item))

    def write(self) -> Path:
        events = {"type": "FeatureCollection", "features": self._events}
        (self.root / EVENTS_FILE).write_text(json.dumps(events))
        (self.root / SPLITS_DIR).mkdir(parents=True, exist_ok=True)
        for split, lines in self._splits.items():
            (self.root / SPLITS_DIR / split.csv_name).write_text("\n".join(lines) + "\n")
        return self.root


@pytest.fixture
def dataset(tmp_path: Path) -> FakeDataset:
    fake = FakeDataset(tmp_path)
    fake.add_chip("Bolivia_103757", Split.BOLIVIA, "2018-02-15")
    fake.add_chip("Mekong_1111", Split.TRAIN, "2018-08-05")
    return fake


class TestParseSplitCsv:
    def test_yields_one_entry_per_line(self, tmp_path: Path):
        entries = parse_split_csv(split_line("Ghana_1") + "\n\n", Split.TEST, tmp_path)
        assert [(e.chip_id, e.split) for e in entries] == [("Ghana_1", Split.TEST)]

    def test_resolves_s1_and_label_paths(self, tmp_path: Path):
        (entry,) = parse_split_csv(split_line("Ghana_1"), Split.TEST, tmp_path)
        assert entry.s1_path == tmp_path / HAND_LABELED_DIR / "S1Hand" / "Ghana_1_S1Hand.tif"
        assert (
            entry.label_path == tmp_path / HAND_LABELED_DIR / "LabelHand" / "Ghana_1_LabelHand.tif"
        )

    def test_rejects_pair_from_different_chips(self, tmp_path: Path):
        with pytest.raises(ChipCatalogError, match="Ghana_1"):
            parse_split_csv("Ghana_1_S1Hand.tif,Ghana_2_LabelHand.tif", Split.TEST, tmp_path)


class TestParseEvents:
    def test_keys_events_by_location_with_typed_fields(self):
        events = parse_events({"features": [event_feature("Sri-Lanka", 10, "2017/05/30")]})
        event = events["Sri-Lanka"]
        assert (event.event_id, event.s1_date, event.rel_orbit_num) == (10, date(2017, 5, 30), 26)
        assert (event.iso_cc, event.orbit) == ("SRI", "ASCENDING")


class TestEventFor:
    EVENTS = parse_events({"features": [event_feature("Cambodia", 4, "2018/08/05")]})

    def test_mekong_chips_belong_to_the_cambodia_event(self):
        assert event_for("Mekong_1111", self.EVENTS).event_id == 4

    def test_unknown_location_raises(self):
        with pytest.raises(ChipCatalogError, match="Atlantis"):
            event_for("Atlantis_1", self.EVENTS)


class TestParseStacItem:
    def test_reads_acquisition_date_and_footprint_wkt(self):
        chip = parse_stac_item(stac_item("Ghana_1", "2018-09-18"))
        assert (chip.acquired, chip.footprint_wkt) == (date(2018, 9, 18), SQUARE_WKT)

    def test_keeps_geojson_footprint_for_spatial_search(self):
        chip = parse_stac_item(stac_item("Ghana_1", "2018-09-18"))
        assert chip.footprint == {"type": "Polygon", "coordinates": SQUARE}

    @pytest.mark.parametrize(
        "geometry_type, coordinates",
        [("Polygon", SQUARE + SQUARE), ("MultiPolygon", [SQUARE])],
        ids=["polygon-with-hole", "multipolygon"],
    )
    def test_rejects_anything_but_a_simple_polygon(self, geometry_type, coordinates):
        with pytest.raises(ChipCatalogError, match="Ghana_1"):
            parse_stac_item(stac_item("Ghana_1", "2018-09-18", coordinates, geometry_type))


class TestBuildChipRecords:
    def test_joins_split_stac_and_event_per_chip(self, dataset: FakeDataset):
        records = build_chip_records(dataset.write(), expected_count=2)
        mekong = next(r for r in records if r.chip_id == "Mekong_1111")
        assert (mekong.location, mekong.event_id, mekong.split) == ("Mekong", 4, "train")
        assert (mekong.s1_date, mekong.footprint_wkt) == (date(2018, 8, 5), SQUARE_WKT)
        assert mekong.s1_path.endswith("Mekong_1111_S1Hand.tif")

    def test_flags_bolivia_hold_out_only(self, dataset: FakeDataset):
        records = build_chip_records(dataset.write(), expected_count=2)
        assert {r.chip_id: r.is_bolivia for r in records} == {
            "Bolivia_103757": True,
            "Mekong_1111": False,
        }

    def test_rejects_chip_listed_in_two_splits(self, dataset: FakeDataset):
        dataset.add_split_line(Split.TEST, split_line("Mekong_1111"))
        with pytest.raises(ChipCatalogError, match="Mekong_1111"):
            build_chip_records(dataset.write(), expected_count=3)

    def test_rejects_acquisition_date_that_differs_from_event(self, dataset: FakeDataset):
        dataset.add_chip("Mekong_2222", Split.VALID, "2018-08-04")
        with pytest.raises(ChipCatalogError, match="Mekong_2222"):
            build_chip_records(dataset.write(), expected_count=3)

    def test_missing_stac_item_names_the_chip(self, dataset: FakeDataset):
        dataset.add_split_line(Split.VALID, split_line("Mekong_3333"))
        with pytest.raises(ChipCatalogError, match="Mekong_3333"):
            build_chip_records(dataset.write(), expected_count=3)

    def test_rejects_unexpected_chip_count(self, dataset: FakeDataset):
        with pytest.raises(ChipCatalogError, match="expected 446"):
            build_chip_records(dataset.write())
