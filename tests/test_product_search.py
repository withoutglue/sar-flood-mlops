from datetime import date, datetime

import pytest

from sarflood.data.chip_catalog import FloodEvent, StacChip
from sarflood.ingest.product_search import (
    GRD_COLLECTION,
    PostActivationQuery,
    ProductNotFoundError,
    SourceProductQuery,
    find_first_product_after,
    find_source_products,
    polygon_contains,
    post_activation_search_params,
    query_for_chip,
    search_params,
)


def square(x0: float, y0: float, size: float) -> dict:
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Polygon", "coordinates": [ring]}


CHIP_FOOTPRINT = square(10.0, 10.0, 0.05)
QUERY = SourceProductQuery(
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
    start="2018-09-18T18:18:08Z",
    polarizations=("VV", "VH"),
    mode="IW",
) -> dict:
    return {
        "id": product_id,
        "geometry": geometry,
        "properties": {
            "platform": "SENTINEL-1B",
            "start_datetime": start,
            "sat:relative_orbit": relative_orbit,
            "sat:orbit_state": orbit_state,
            "s1:product_timeliness": timeliness,
            "sar:polarizations": list(polarizations),
            "sar:instrument_mode": mode,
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


class TestFindSourceProducts:
    def test_ignores_products_from_other_orbits(self):
        on_orbit = grd_item("S1B_ON_ORBIT", square(9, 9, 2))
        other_track = grd_item("S1B_OTHER_TRACK", square(9, 9, 2), relative_orbit=48)
        descending = grd_item("S1B_DESCENDING", square(9, 9, 2), orbit_state="descending")
        matches = find_source_products(QUERY, search_returning(other_track, on_orbit, descending))
        assert [m.product_id for m in matches] == ["S1B_ON_ORBIT"]

    def test_prefers_the_frame_that_contains_the_whole_chip(self):
        containing = grd_item("S1B_CONTAINS", square(9, 9, 2))
        overlapping = grd_item("S1B_OVERLAPS", square(10.02, 9, 2))
        matches = find_source_products(QUERY, search_returning(overlapping, containing))
        assert [(m.product_id, m.contains_target) for m in matches] == [("S1B_CONTAINS", True)]

    def test_returns_every_overlapping_frame_when_none_contains_the_chip(self):
        south = grd_item("S1B_SOUTH", square(9, 8.0, 2.03))
        north = grd_item("S1B_NORTH", square(9, 10.03, 2))
        matches = find_source_products(QUERY, search_returning(south, north))
        assert {(m.product_id, m.contains_target) for m in matches} == {
            ("S1B_SOUTH", False),
            ("S1B_NORTH", False),
        }

    def test_prefers_archive_slice_over_near_real_time_duplicate(self):
        archive = grd_item("S1A_ARCHIVE", square(9, 9, 2))
        near_real_time = grd_item("S1A_NRT", square(9, 9, 2), timeliness="NRT-3h")
        matches = find_source_products(QUERY, search_returning(near_real_time, archive))
        assert [(m.product_id, m.timeliness) for m in matches] == [("S1A_ARCHIVE", "Fast-24h")]

    def test_keeps_near_real_time_product_when_it_is_the_only_one(self):
        near_real_time = grd_item("S1A_NRT", square(9, 9, 2), timeliness="NRT-3h")
        matches = find_source_products(QUERY, search_returning(near_real_time))
        assert [m.product_id for m in matches] == ["S1A_NRT"]

    def test_copies_platform_and_start_time(self):
        (match,) = find_source_products(QUERY, search_returning(grd_item("S1B_X", square(9, 9, 2))))
        assert (match.platform, match.start_datetime) == ("SENTINEL-1B", "2018-09-18T18:18:08Z")

    def test_no_product_on_the_orbit_raises(self):
        with pytest.raises(ProductNotFoundError, match="relative orbit 147"):
            find_source_products(QUERY, search_returning())


AOI = square(30.0, -20.0, 0.5)
POST_ACTIVATION = PostActivationQuery(footprint=AOI, after=datetime(2026, 1, 10), window_days=12)


def post_activation_item(product_id: str, start: str, geometry=None, **kwargs) -> dict:
    return grd_item(product_id, geometry or square(29, -21, 3), start=start, **kwargs)


class TestFindFirstProductAfter:
    def test_searches_the_window_after_the_activation(self):
        params = post_activation_search_params(POST_ACTIVATION)
        assert params["datetime"] == "2026-01-10T00:00:00Z/2026-01-22T00:00:00Z"
        assert params["intersects"] == AOI

    def test_picks_the_earliest_dual_pol_iw_acquisition(self):
        later = post_activation_item("S1C_LATER", "2026-01-15T03:00:00Z")
        earliest = post_activation_item("S1D_EARLIEST", "2026-01-12T03:00:00Z")
        single_pol = post_activation_item(
            "S1C_VV_ONLY", "2026-01-11T03:00:00Z", polarizations=["VV"]
        )
        wide_swath = post_activation_item("S1C_EW", "2026-01-10T12:00:00Z", mode="EW")
        search = search_returning(later, single_pol, earliest, wide_swath)
        assert find_first_product_after(POST_ACTIVATION, search).product_id == "S1D_EARLIEST"

    def test_a_frame_containing_the_whole_aoi_beats_an_earlier_partial_one(self):
        partial = post_activation_item("S1C_PARTIAL", "2026-01-11T03:00:00Z", square(30.2, -21, 3))
        containing = post_activation_item("S1D_CONTAINS", "2026-01-14T03:00:00Z")
        match = find_first_product_after(POST_ACTIVATION, search_returning(partial, containing))
        assert (match.product_id, match.contains_target) == ("S1D_CONTAINS", True)

    def test_falls_back_to_the_earliest_partial_frame(self):
        partial = post_activation_item("S1C_PARTIAL", "2026-01-11T03:00:00Z", square(30.2, -21, 3))
        match = find_first_product_after(POST_ACTIVATION, search_returning(partial))
        assert (match.product_id, match.contains_target) == ("S1C_PARTIAL", False)

    def test_no_dual_pol_iw_product_in_the_window_raises(self):
        single_pol = post_activation_item(
            "S1C_VV_ONLY", "2026-01-11T03:00:00Z", polarizations=["VV"]
        )
        with pytest.raises(ProductNotFoundError, match="2026-01-10"):
            find_first_product_after(POST_ACTIVATION, search_returning(single_pol))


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
