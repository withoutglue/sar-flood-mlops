"""The U-Net segmenter inside the logged pyfunc, saved and loaded as the gate loads it."""

import copy
import pickle
import socket

import mlflow
import numpy as np
import pytest
import torch

from sarflood.models.pyfunc import NO_DATA, WaterMaskModel, pyfunc_spec
from sarflood.models.unet import UNetSegmenter, UNetSpec
from sarflood.preprocess.chips import ChipPathConfig

CHIP_PATH = ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))
RANDOM_INIT = UNetSpec(encoder="resnet18", encoder_weights=None)


def random_segmenter() -> UNetSegmenter:
    torch.manual_seed(0)
    return UNetSegmenter(RANDOM_INIT.build_module(), RANDOM_INIT)


def sigma0_db(batch: int, rows: int, cols: int) -> np.ndarray:
    db = np.random.default_rng(2).normal(-15, 6, size=(batch, 2, rows, cols)).astype(np.float32)
    db[0, :, :3, :3] = np.nan
    return db


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    model = WaterMaskModel(random_segmenter(), CHIP_PATH)
    path = tmp_path_factory.mktemp("unet") / "water_mask"
    mlflow.pyfunc.save_model(str(path), **pyfunc_spec(model, sigma0_db(1, 64, 64)))
    return model, mlflow.pyfunc.load_model(str(path))


@pytest.mark.parametrize("shape", [(256, 256), (100, 70)])
def test_predicts_one_water_flag_per_pixel_for_any_size(shape):
    images = np.random.default_rng(0).random((3, 2, *shape), dtype=np.float32)
    water = random_segmenter().predict_water(images)
    assert water.shape == (3, *shape) and water.dtype == bool


def test_loaded_pyfunc_predicts_like_the_trained_model(saved):
    model, loaded = saved
    db = sigma0_db(2, 128, 96)
    mask = loaded.predict(db)
    np.testing.assert_array_equal(mask, model.predict(None, db))
    assert (mask[0, :3, :3] == NO_DATA).all()


def test_logged_requirements_include_torch_and_smp(saved, tmp_path):
    model, _ = saved
    requirements = pyfunc_spec(model, sigma0_db(1, 32, 32))["pip_requirements"]
    assert any(r.startswith("torch==") for r in requirements)
    assert any(r.startswith("segmentation-models-pytorch==") for r in requirements)


def test_unpickling_needs_no_network_even_for_pretrained_specs(monkeypatch):
    pretrained = UNetSpec(encoder="resnet18", encoder_weights="imagenet")
    segmenter = UNetSegmenter(random_segmenter().module, pretrained)  # no download in tests
    images = np.random.default_rng(1).random((1, 2, 64, 64), dtype=np.float32)
    data = pickle.dumps(segmenter)

    def refuse(*args, **kwargs):
        raise OSError("network used while loading the model")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    restored = pickle.loads(data)
    np.testing.assert_array_equal(restored.predict_water(images), segmenter.predict_water(images))


def test_a_vv_only_model_takes_both_channels_and_ignores_vh():
    vv_only = UNetSpec(encoder="resnet18", encoder_weights=None, channels=("vv",))
    torch.manual_seed(0)
    segmenter = UNetSegmenter(vv_only.build_module(), vv_only)
    images = np.random.default_rng(3).random((2, 2, 64, 64), dtype=np.float32)
    other_vh = images.copy()
    other_vh[:, 1] = np.random.default_rng(4).random((2, 64, 64), dtype=np.float32)
    np.testing.assert_array_equal(
        segmenter.predict_water(images), segmenter.predict_water(other_vh)
    )


def test_a_model_pickled_before_channel_selection_loads_as_vv_and_vh():
    segmenter = random_segmenter()
    state = segmenter.__getstate__()
    legacy_spec = copy.copy(state["spec"])
    del legacy_spec.__dict__["channels"]  # as pickled before channel selection existed
    state["spec"] = legacy_spec
    restored = UNetSegmenter.__new__(UNetSegmenter)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    assert restored.spec.channels == ("vv", "vh")
    images = np.random.default_rng(1).random((1, 2, 64, 64), dtype=np.float32)
    np.testing.assert_array_equal(restored.predict_water(images), segmenter.predict_water(images))
