from datetime import date, datetime

import pytest

from sarflood.ingest.ems import (
    ACTIVATIONS_INFO_URL,
    UnsupportedGeometryError,
    largest_activations,
    list_flood_activations,
    parse_activation,
    polygon_from_wkt,
)

SMALL_WKT = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
LARGE_WKT = "POLYGON ((10 10, 13 10, 13 13, 10 13, 10 10))"


def info(code: str, category: str = "Flood", event_time: str = "2026-01-10T00:00:00") -> dict:
    return {"code": code, "category": category, "eventTime": event_time}


def detail(code: str, max_extent="1000.5", aois=(("Small", 1, SMALL_WKT),)) -> dict:
    return {
        "code": code,
        "name": f"Flood {code}",
        "eventTime": "2026-01-10T00:00:00",
        "countries": [{"name": "Mozambique"}],
        "stats": {"max_extent": max_extent},
        "aois": [{"name": name, "number": n, "extent": wkt} for name, n, wkt in aois],
    }


class FakeEmsApi:
    def __init__(self, infos: list[dict], details: dict[str, dict]):
        self._infos, self._details = infos, details

    def __call__(self, url: str) -> dict:
        if url.startswith(ACTIVATIONS_INFO_URL):
            return {"results": self._infos, "next": None}
        code = url.rsplit("code=", 1)[1]
        return {"count": 1, "next": None, "results": [self._details[code]]}


class TestPolygonFromWkt:
    def test_parses_a_simple_polygon(self):
        assert polygon_from_wkt(SMALL_WKT) == {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]],
        }

    def test_keeps_only_the_outline_of_a_polygon_with_holes(self):
        with_hole = "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 1))"
        assert polygon_from_wkt(with_hole)["coordinates"] == [
            [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]
        ]

    def test_rejects_other_geometry_types(self):
        with pytest.raises(UnsupportedGeometryError, match="MULTIPOLYGON"):
            polygon_from_wkt("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))")


class TestParseActivation:
    def test_reads_identity_time_and_extent(self):
        activation = parse_activation(detail("EMSR857"))
        assert (activation.code, activation.event_time, activation.max_extent) == (
            "EMSR857",
            datetime(2026, 1, 10),
            1000.5,
        )
        assert activation.countries == ["Mozambique"]

    def test_missing_extent_counts_as_zero(self):
        assert parse_activation(detail("EMSR926", max_extent="-")).max_extent == 0.0

    def test_orders_aois_largest_first(self):
        aois = (("Small", 1, SMALL_WKT), ("Large", 2, LARGE_WKT))
        activation = parse_activation(detail("EMSR857", aois=aois))
        assert [aoi.name for aoi in activation.aois] == ["Large", "Small"]


class TestListFloodActivations:
    def test_keeps_floods_since_the_given_date(self):
        api = FakeEmsApi(
            infos=[
                info("EMSR1"),
                info("EMSR2", category="Wildfire"),
                info("EMSR3", event_time="2025-06-01T00:00:00"),
            ],
            details={"EMSR1": detail("EMSR1")},
        )
        activations = list_flood_activations(since=date(2025, 11, 30), fetch_json=api)
        assert [a.code for a in activations] == ["EMSR1"]


def test_largest_activations_ranks_by_max_extent():
    activations = [parse_activation(detail(c, max_extent=e)) for c, e in [("A", 5), ("B", 9)]]
    assert [a.code for a in largest_activations(activations, count=1)] == ["B"]
