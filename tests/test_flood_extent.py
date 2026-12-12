"""Flood extent: Water mask minus Permanent water, small regions removed, polygons."""

from dataclasses import replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin

from sarflood.flood_extent import (
    FLOOD,
    NOT_FLOOD,
    DerivedSettings,
    FloodExtentConfig,
    MinMappingUnits,
    MmuCalibration,
    SceneFloodExtent,
    derive_flood_extent,
    flood_extent,
    flood_polygon_rows,
    flood_polygons,
    load_flood_extent_config,
    pending_predictions,
    remove_small_regions,
    scene_flood_extent_record,
)
from sarflood.infer import ScenePredictionRecord
from sarflood.ingest.jrc_gsw import GSW_VERSION
from sarflood.models.pyfunc import DRY, NO_DATA, WATER

W, D, N = WATER, DRY, NO_DATA
F, X = FLOOD, NOT_FLOOD
GRID = from_origin(10.0, 50.0, 1.0, 1.0)  # whole-degree pixels keep coordinates readable


class TestFloodExtent:
    def test_water_that_is_not_permanent_is_flood_and_no_data_stays_no_data(self):
        water_mask = np.array([[W, W, D, D, N, N]], dtype=np.uint8)
        permanent = np.array([[False, True, False, True, False, True]])
        assert flood_extent(water_mask, permanent).tolist() == [[F, X, X, X, N, N]]


class TestRemoveSmallRegions:
    def test_flood_regions_below_the_minimum_mapping_unit_become_not_flood(self):
        flood = np.array(
            [
                [F, F, X, X, X, X],
                [X, X, X, F, F, X],
                [X, X, X, F, F, X],
            ],
            dtype=np.uint8,
        )
        kept = remove_small_regions(flood, min_pixels=4)
        assert kept.tolist() == [
            [X, X, X, X, X, X],
            [X, X, X, F, F, X],
            [X, X, X, F, F, X],
        ]

    def test_diagonal_neighbours_are_separate_regions(self):
        flood = np.array([[F, X, X], [X, F, X], [X, X, X]], dtype=np.uint8)
        assert (remove_small_regions(flood, min_pixels=2) == X).all()

    def test_a_small_dry_hole_inside_a_flood_region_stays_dry(self):
        flood = np.full((5, 5), F, dtype=np.uint8)
        flood[2, 2] = X
        kept = remove_small_regions(flood, min_pixels=4)
        assert kept[2, 2] == X and (kept == F).sum() == 24

    def test_no_data_is_kept_and_does_not_count_towards_a_region(self):
        flood = np.array([[F, N, N], [F, N, N], [X, X, X]], dtype=np.uint8)
        kept = remove_small_regions(flood, min_pixels=3)
        assert kept.tolist() == [[X, N, N], [X, N, N], [X, X, X]]

    def test_a_minimum_of_one_pixel_keeps_everything(self):
        flood = np.array([[F, X], [N, F]], dtype=np.uint8)
        assert remove_small_regions(flood, min_pixels=1).tolist() == flood.tolist()


class TestFloodPolygons:
    def test_a_flood_region_becomes_one_polygon_in_lon_lat(self):
        flood = np.array([[X, X, X], [X, F, F], [N, F, F]], dtype=np.uint8)
        assert flood_polygons(flood, GRID) == [
            "POLYGON ((11.0 49.0, 11.0 47.0, 13.0 47.0, 13.0 49.0, 11.0 49.0))"
        ]

    def test_a_dry_hole_becomes_an_inner_ring(self):
        flood = np.full((3, 3), F, dtype=np.uint8)
        flood[1, 1] = X
        assert flood_polygons(flood, GRID) == [
            "POLYGON ((10.0 50.0, 10.0 47.0, 13.0 47.0, 13.0 50.0, 10.0 50.0), "
            "(11.0 49.0, 12.0 49.0, 12.0 48.0, 11.0 48.0, 11.0 49.0))"
        ]

    def test_long_edges_are_split_so_geography_arcs_stay_on_the_pixel_edge(self):
        # GEOGRAPHY reads an edge as a great-circle arc, which bows away from a long
        # east-west pixel edge; 250-pixel edges become 3 segments of at most 100 pixels.
        flood = np.full((1, 250), F, dtype=np.uint8)
        (polygon,) = flood_polygons(flood, GRID)
        ring = [tuple(map(float, point.split())) for point in polygon[10:-2].split(", ")]
        steps = [max(abs(b[0] - a[0]), abs(b[1] - a[1])) for a, b in pairwise(ring)]
        assert max(steps) <= 100 and len(ring) == 9
        assert {(10.0, 50.0), (10.0, 49.0), (260.0, 49.0), (260.0, 50.0)} <= set(ring)

    def test_separate_regions_are_separate_polygons_and_no_flood_gives_none(self):
        flood = np.array([[F, X, F]], dtype=np.uint8)
        assert len(flood_polygons(flood, GRID)) == 2
        assert flood_polygons(np.array([[X, N]], dtype=np.uint8), GRID) == []


class TestDeriveFloodExtent:
    def test_fractions_are_shares_of_the_pixels_with_data(self):
        water_mask = np.array(
            [
                [W, W, W, D],
                [W, W, W, D],
                [W, D, N, N],
            ],
            dtype=np.uint8,
        )
        permanent = np.zeros(water_mask.shape, dtype=bool)
        permanent[:, 2:] = True  # the third column's water is a river
        extent = derive_flood_extent(water_mask, permanent, GRID, min_mapping_unit_px=3)
        # 10 pixels with data; Permanent water at (0,2), (0,3), (1,2), (1,3)
        assert extent.permanent_water_fraction == 0.4
        # Flood: the 2x2 block plus (2,0), one region of 5 pixels
        assert extent.flood_fraction == 0.5
        assert len(extent.polygons) == 1

    def test_flood_removed_as_too_small_is_not_counted(self):
        water_mask = np.array([[W, D, D, D]], dtype=np.uint8)
        permanent = np.zeros(water_mask.shape, dtype=bool)
        extent = derive_flood_extent(water_mask, permanent, GRID, min_mapping_unit_px=2)
        assert extent.flood_fraction == 0.0 and extent.polygons == []

    def test_a_mask_without_data_has_no_fractions(self):
        water_mask = np.full((2, 2), N, dtype=np.uint8)
        permanent = np.zeros(water_mask.shape, dtype=bool)
        extent = derive_flood_extent(water_mask, permanent, GRID, min_mapping_unit_px=1)
        assert extent.permanent_water_fraction is None and extent.flood_fraction is None

    def test_each_derivation_gets_its_own_id(self):
        water_mask = np.array([[W]], dtype=np.uint8)
        permanent = np.zeros(water_mask.shape, dtype=bool)
        first = derive_flood_extent(water_mask, permanent, GRID, min_mapping_unit_px=1)
        second = derive_flood_extent(water_mask, permanent, GRID, min_mapping_unit_px=1)
        assert first.flood_extent_id != second.flood_extent_id


REPO_CONFIG = Path(__file__).parents[1] / "configs" / "flood_extent.yaml"


class TestFloodExtentConfig:
    def test_repo_config_uses_occurrence_50_and_half_a_hectare(self):
        assert load_flood_extent_config(REPO_CONFIG) == FloodExtentConfig(
            min_occurrence=50, min_mapping_unit_px=50
        )

    @pytest.mark.parametrize("min_occurrence, min_mapping_unit_px", [(0, 50), (101, 50), (50, 0)])
    def test_settings_outside_their_range_are_refused(self, min_occurrence, min_mapping_unit_px):
        with pytest.raises(ValueError):
            FloodExtentConfig(min_occurrence, min_mapping_unit_px)


PREDICTION = ScenePredictionRecord(
    scene_id="EMSR861_AOI05",
    scene_path="/Volumes/workspace/sarflood_dev/landing/EMSR861_AOI05.tif",
    water_mask_path="/Volumes/workspace/sarflood_dev/predictions/water_mask/v1/EMSR861_AOI05.tif",
    rows=9495,
    cols=17106,
    valid_fraction=0.89,
    water_fraction=0.1,
    model_name="workspace.sarflood_dev.water_mask",
    model_version="1",
    dataset_version="a431b72e",
    processing_chain_version="raw-path-1+sarsen-0.9.6+xarray-sentinel-0.9.7",
    predicted_at=datetime(2026, 12, 11, 6, 0, tzinfo=UTC),
)
EXTENT = SceneFloodExtent(
    polygons=["POLYGON ((0.0 0.0, 0.0 1.0, 1.0 1.0, 0.0 0.0))", "POLYGON ((2.0 0.0, ...))"],
    permanent_water_fraction=0.03,
    flood_fraction=0.07,
    flood_extent_id="f00d",
)
CONFIG = FloodExtentConfig(min_occurrence=50, min_mapping_unit_px=50)


class TestRecords:
    def test_polygon_rows_carry_the_scene_lineage_and_their_flood_extent_id(self):
        rows = flood_polygon_rows(PREDICTION, EXTENT)
        assert [row.polygon_index for row in rows] == [0, 1]
        assert [row.wkt for row in rows] == EXTENT.polygons
        first = rows[0]
        assert (first.flood_extent_id, first.scene_id) == ("f00d", "EMSR861_AOI05")
        assert (first.model_name, first.model_version, first.dataset_version) == (
            "workspace.sarflood_dev.water_mask",
            "1",
            "a431b72e",
        )
        assert first.processing_chain_version == PREDICTION.processing_chain_version

    def test_summary_row_has_area_fractions_settings_and_lineage(self):
        record = scene_flood_extent_record(PREDICTION, EXTENT, CONFIG, flood_area_m2=1.5e7)
        assert record.flood_extent_id == "f00d"
        assert record.flood_area_m2 == 1.5e7 and record.n_polygons == 2
        assert (record.permanent_water_fraction, record.flood_fraction) == (0.03, 0.07)
        assert record.permanent_water_source == "gsw-1.4-2021"
        assert (record.min_occurrence, record.min_mapping_unit_px) == (50, 50)
        assert (record.scene_id, record.model_version, record.dataset_version) == (
            "EMSR861_AOI05",
            "1",
            "a431b72e",
        )
        assert record.processing_chain_version == PREDICTION.processing_chain_version


def calibration(version: str, mmu: int, day: int, min_occurrence: int = 50, source=GSW_VERSION):
    return MmuCalibration(
        model_name="workspace.sarflood_dev.water_mask",
        model_version=version,
        permanent_water_source=source,
        min_occurrence=min_occurrence,
        min_mapping_unit_px=mmu,
        calibrated_at=datetime(2026, 12, day, tzinfo=UTC),
    )


class TestMinMappingUnits:
    def test_the_latest_calibration_of_the_model_version_wins(self):
        units = MinMappingUnits.from_calibrations(
            CONFIG, [calibration("1", 10, day=13), calibration("1", 5, day=12)]
        )
        assert units.config_for(PREDICTION) == FloodExtentConfig(50, min_mapping_unit_px=10)

    def test_a_model_version_without_calibration_uses_the_config_value(self):
        units = MinMappingUnits.from_calibrations(CONFIG, [calibration("2", 10, day=13)])
        assert units.config_for(PREDICTION) == CONFIG

    def test_a_calibration_under_other_permanent_water_settings_does_not_apply(self):
        units = MinMappingUnits.from_calibrations(
            CONFIG,
            [
                calibration("1", 5, day=12),
                calibration("1", 10, day=13, min_occurrence=60),
                calibration("1", 25, day=14, source="gsw-1.5-2025"),
            ],
        )
        assert units.config_for(PREDICTION).min_mapping_unit_px == 5


def derived_under(mmu: int, prediction: ScenePredictionRecord = PREDICTION) -> DerivedSettings:
    return DerivedSettings(
        scene_id=prediction.scene_id,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        permanent_water_source=GSW_VERSION,
        min_occurrence=50,
        min_mapping_unit_px=mmu,
    )


class TestPendingPredictions:
    def test_a_scene_derived_under_its_current_settings_is_not_pending(self):
        units = MinMappingUnits.from_calibrations(CONFIG, [])
        assert pending_predictions([PREDICTION], {derived_under(50)}, units) == []

    def test_a_scene_whose_model_version_was_calibrated_since_is_derived_again(self):
        units = MinMappingUnits.from_calibrations(CONFIG, [calibration("1", 10, day=13)])
        assert pending_predictions([PREDICTION], {derived_under(50)}, units) == [PREDICTION]
        assert pending_predictions([PREDICTION], {derived_under(10)}, units) == []

    def test_each_model_version_is_checked_against_its_own_unit(self):
        v2 = replace(PREDICTION, model_version="2")
        units = MinMappingUnits.from_calibrations(CONFIG, [calibration("2", 10, day=13)])
        derived = {derived_under(50), derived_under(50, v2)}
        assert pending_predictions([PREDICTION, v2], derived, units) == [v2]
