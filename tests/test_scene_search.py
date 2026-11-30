from datetime import date

import pytest

from sarflood.data.chip_catalog import FloodEvent, StacChip
from sarflood.ingest.scene_search import (
    GRD_COLLECTION,
    SceneNotFoundError,
    SceneQuery,
    find_source_scenes,
    polygon_contains,
    query_for_chip,
    search_params,
)


def square(x0: float, y0: float, size: float) -> dict:
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Polygon", "coordinates": [ring]}


CHIP_FOOTPRINT = square(10.0, 10.0, 0.05)
QUERY = SceneQuery(
    footprint=CHIP_FOOTPRINT,
    acquired=date(2018, 9, 18),
    relative_orbit=147,
    orbit_state="ascending",
)


def grd_item(
    product_id: str,
    geometry: dict,
    relative_orbit=147,
    orbit_state="ascending",
    timeliness="Fast-24h",
) -> dict:
    return {
        "id": product_id,
        "geometry": geometry,
        "properties": {
            "platform": "SENTINEL-1B",
            "start_datetime": "2018-09-18T18:18:08Z",
            "sat:relative_orbit": relative_orbit,
            "sat:orbit_state": orbit_state,
            "s1:product_timeliness": timeliness,
        },
    }


def search_returning(*items: dict):
    def search(params: dict) -> list[dict]:
        return list(items)

    return search


class TestQueryForChip:
    def test_takes_footprint_from_chip_and_orbit_from_event(self):
        chip = StacChip("Ghana_1", date(2018, 9, 18), "POLYGON (...)", CHIP_FOOTPRINT)
        event = FloodEvent(2, "Ghana", "GHA", date(2018, 9, 18), "ASCENDING", 147)
        assert query_for_chip(chip, event) == QUERY


class TestSearchParams:
    def test_searches_grd_over_the_whole_acquisition_day(self):
        params = search_params(QUERY)
        assert params["collections"] == [GRD_COLLECTION]
        assert params["datetime"] == "2018-09-18T00:00:00Z/2018-09-18T23:59:59Z"
        assert params["intersects"] == CHIP_FOOTPRINT


class TestFindSourceScenes:
    def test_ignores_scenes_from_other_orbits(self):
        on_orbit = grd_item("S1B_ON_ORBIT", square(9, 9, 2))
        other_track = grd_item("S1B_OTHER_TRACK", square(9, 9, 2), relative_orbit=48)
        descending = grd_item("S1B_DESCENDING", square(9, 9, 2), orbit_state="descending")
        matches = find_source_scenes(QUERY, search_returning(other_track, on_orbit, descending))
        assert [m.product_id for m in matches] == ["S1B_ON_ORBIT"]

    def test_prefers_the_frame_that_contains_the_whole_chip(self):
        containing = grd_item("S1B_CONTAINS", square(9, 9, 2))
        overlapping = grd_item("S1B_OVERLAPS", square(10.02, 9, 2))
        matches = find_source_scenes(QUERY, search_returning(overlapping, containing))
        assert [(m.product_id, m.contains_chip) for m in matches] == [("S1B_CONTAINS", True)]

    def test_returns_every_overlapping_frame_when_none_contains_the_chip(self):
        south = grd_item("S1B_SOUTH", square(9, 8.0, 2.03))
        north = grd_item("S1B_NORTH", square(9, 10.03, 2))
        matches = find_source_scenes(QUERY, search_returning(south, north))
        assert {(m.product_id, m.contains_chip) for m in matches} == {
            ("S1B_SOUTH", False),
            ("S1B_NORTH", False),
        }

    def test_prefers_archive_slice_over_near_real_time_duplicate(self):
        archive = grd_item("S1A_ARCHIVE", square(9, 9, 2))
        near_real_time = grd_item("S1A_NRT", square(9, 9, 2), timeliness="NRT-3h")
        matches = find_source_scenes(QUERY, search_returning(near_real_time, archive))
        assert [(m.product_id, m.timeliness) for m in matches] == [("S1A_ARCHIVE", "Fast-24h")]

    def test_keeps_near_real_time_product_when_it_is_the_only_one(self):
        near_real_time = grd_item("S1A_NRT", square(9, 9, 2), timeliness="NRT-3h")
        matches = find_source_scenes(QUERY, search_returning(near_real_time))
        assert [m.product_id for m in matches] == ["S1A_NRT"]

    def test_copies_platform_and_start_time(self):
        (match,) = find_source_scenes(QUERY, search_returning(grd_item("S1B_X", square(9, 9, 2))))
        assert (match.platform, match.start_datetime) == ("SENTINEL-1B", "2018-09-18T18:18:08Z")

    def test_no_scene_on_the_orbit_raises(self):
        with pytest.raises(SceneNotFoundError, match="relative orbit 147"):
            find_source_scenes(QUERY, search_returning())


class TestPolygonContains:
    def test_inner_polygon_is_contained(self):
        assert polygon_contains(square(0, 0, 10), square(2, 2, 1))

    def test_polygon_crossing_the_edge_is_not_contained(self):
        assert not polygon_contains(square(0, 0, 10), square(9.5, 2, 1))

    def test_any_part_of_a_multipolygon_may_contain_it(self):
        multi = {
            "type": "MultiPolygon",
            "coordinates": [square(50, 50, 1)["coordinates"], square(0, 0, 10)["coordinates"]],
        }
        assert polygon_contains(multi, square(2, 2, 1))
