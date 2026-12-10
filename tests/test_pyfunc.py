"""The logged model, saved and loaded with MLflow, as batch inference will load it."""

import mlflow
import numpy as np
import pytest

from sarflood.models.baseline import OtsuBaseline
from sarflood.models.pyfunc import NO_DATA, WaterMaskModel, pyfunc_spec
from sarflood.preprocess.chips import ChipPathConfig, apply_chip_path

CONFIG = ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))
VH_THRESHOLD = 0.4  # Chip-path value; -20 dB VH


def sigma0_db(batch: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    db = rng.normal(-15, 8, size=(batch, 2, size, size)).astype(np.float32)
    db[0, 0, 0, :5] = np.nan
    db[-1, 1, 3, 3] = -np.inf
    return db


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "water_mask"
    model = WaterMaskModel(OtsuBaseline(VH_THRESHOLD), CONFIG)
    mlflow.pyfunc.save_model(str(path), **pyfunc_spec(model, sigma0_db(1, 16)))
    return mlflow.pyfunc.load_model(str(path))


class TestPyfuncConsistency:
    def test_chip_path_inside_the_pyfunc_equals_the_standalone_chip_path(self, loaded):
        db = sigma0_db(3, 32)
        images, valid = loaded.unwrap_python_model().chip_path_tensors(db)
        for i, sample in enumerate(db):
            expected_image, expected_valid = apply_chip_path(sample, CONFIG)
            np.testing.assert_array_equal(images[i], expected_image)
            np.testing.assert_array_equal(valid[i], expected_valid)
        assert images.dtype == np.float32


class TestWaterMaskPrediction:
    def test_marks_water_dry_and_no_data(self, loaded):
        vv = [-10.0, -10.0, np.nan]
        vh = [-25.0, -10.0, -25.0]  # water, dry, no data in VV
        db = np.array([[[vv], [vh]]], dtype=np.float32)
        mask = loaded.predict(db)
        assert mask.dtype == np.uint8
        assert mask.tolist() == [[[1, 0, NO_DATA]]]

    @pytest.mark.parametrize("size", [256, 512])
    def test_accepts_tiles_and_chips(self, loaded, size):
        mask = loaded.predict(sigma0_db(2, size))
        assert mask.shape == (2, size, size)
