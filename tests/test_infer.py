"""Batch inference on one Scene: Tiles through the model, stitched Water mask, summary row."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from sarflood.infer import (
    ChampionLineage,
    predict_scene,
    prediction_record,
    scenes_to_predict,
    water_mask_path,
    write_water_mask,
)
from sarflood.models.baseline import OtsuBaseline
from sarflood.models.pyfunc import DRY, NO_DATA, WATER, WaterMaskModel
from sarflood.preprocess.chips import ChipPathConfig
from sarflood.scene import Scene

PIXEL_DEG = 8.983152841195215e-05
CONFIG = ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))
OTSU = WaterMaskModel(OtsuBaseline(vh_threshold=0.4), CONFIG)  # VH below -20 dB is water
LINEAGE = ChampionLineage(
    model_name="workspace.sarflood_dev.water_mask", model_version="3", dataset_version="a431b7"
)


def predict_with_otsu(tiles: np.ndarray) -> np.ndarray:
    return OTSU.predict(None, tiles)


def scene(rows: int = 300, cols: int = 200) -> Scene:
    """Left half water (VH -25 dB), right half dry (VH -10 dB), one pixel without VV."""
    db = np.full((2, rows, cols), -10.0, dtype=np.float32)
    db[1, :, : cols // 2] = -25.0
    db[0, 0, 0] = np.nan
    return Scene(
        scene_id="Bolivia_103757_S1Hand",
        path=Path("/landing/Bolivia_103757_S1Hand.tif"),
        db=db,
        crs="EPSG:4326",
        transform=from_origin(-65.0, -14.0, PIXEL_DEG, PIXEL_DEG),
        processing_chain_version="sen1floods11-gee",
    )


class TestPredictScene:
    def test_water_mask_has_the_scene_shape_and_predictions_up_to_the_edges(self):
        mask = predict_scene(predict_with_otsu, scene(300, 200), tile_size=64)
        assert mask.shape == (300, 200) and mask.dtype == np.uint8
        assert mask[0, 0] == NO_DATA
        assert (mask[1:, :100] == WATER).all() and (mask[:, 100:] == DRY).all()

    def test_batches_give_the_same_mask_as_one_call(self):
        whole = predict_scene(predict_with_otsu, scene(130, 70), tile_size=32, batch_size=100)
        batched = predict_scene(predict_with_otsu, scene(130, 70), tile_size=32, batch_size=3)
        np.testing.assert_array_equal(whole, batched)


class TestWriteWaterMask:
    def test_geotiff_keeps_the_scene_grid_and_marks_no_data(self, tmp_path):
        source = scene(40, 30)
        mask = predict_scene(predict_with_otsu, source, tile_size=16)
        path = write_water_mask(tmp_path / "out" / "mask.tif", mask, source)
        with rasterio.open(path) as written:
            assert (written.count, written.height, written.width) == (1, 40, 30)
            assert written.crs.to_string() == "EPSG:4326"
            assert written.transform == source.transform
            assert written.nodata == NO_DATA and written.dtypes[0] == "uint8"
            np.testing.assert_array_equal(written.read(1), mask)

    def test_path_is_per_model_version_so_a_new_champion_never_overwrites(self):
        path = water_mask_path(Path("/Volumes/c/s/predictions"), LINEAGE, "Bolivia_1")
        assert path == Path("/Volumes/c/s/predictions/water_mask/v3/Bolivia_1.tif")


class TestPredictionRecord:
    def test_water_fraction_is_a_share_of_the_pixels_with_data(self):
        mask = np.array([[WATER, DRY], [WATER, NO_DATA]], dtype=np.uint8)
        source = scene(2, 2)
        record = prediction_record(source, mask, LINEAGE, Path("/out/s.tif"))
        assert record.water_fraction == 2 / 3
        assert record.valid_fraction == 0.75

    def test_records_lineage(self):
        source = scene(2, 2)
        mask = np.zeros((2, 2), dtype=np.uint8)
        record = prediction_record(source, mask, LINEAGE, Path("/out/s.tif"))
        assert (record.model_version, record.dataset_version) == ("3", "a431b7")
        assert record.processing_chain_version == "sen1floods11-gee"
        assert record.scene_id == "Bolivia_103757_S1Hand"
        assert record.scene_path == "/landing/Bolivia_103757_S1Hand.tif"

    def test_scene_without_valid_pixels_has_no_water_fraction(self):
        mask = np.full((2, 2), NO_DATA, dtype=np.uint8)
        record = prediction_record(scene(2, 2), mask, LINEAGE, Path("/out/s.tif"))
        assert record.water_fraction is None and record.valid_fraction == 0.0


class TestScenesToPredict:
    def test_skips_scenes_the_current_champion_already_processed(self):
        landing = [Path("/landing/a.tif"), Path("/landing/b.tif"), Path("/landing/c.tif")]
        assert scenes_to_predict(landing, processed_scene_ids={"b"}) == [
            Path("/landing/a.tif"),
            Path("/landing/c.tif"),
        ]

    def test_ignores_files_that_are_not_geotiffs(self):
        landing = [Path("/landing/a.tif"), Path("/landing/a.tif.aux.xml"), Path("/landing/b.TIFF")]
        assert scenes_to_predict(landing, processed_scene_ids=set()) == [
            Path("/landing/a.tif"),
            Path("/landing/b.TIFF"),
        ]
