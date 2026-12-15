"""Fine-tuning for retraining: a capped train sample that keeps every released Label batch
Patch, and a run that starts from a registered U-Net's weights. Uses a local sqlite tracking
store and a random-init encoder, like the smoke-training test."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
import torch
from mlflow import MlflowClient

from sarflood.challenger import load_warm_start, train_and_log, train_challenger
from sarflood.data.dataset_folder import ManifestPatch
from sarflood.data.splits import PatchSplit
from sarflood.models.unet import UNetSpec
from sarflood.retraining import RETRAIN_REQUESTS_TAG, retrain_request_tags
from sarflood.train import (
    PatchTensors,
    TrainConfig,
    Trainer,
    capped_train_patches,
    load_train_config,
    pooled_iou,
    train_unet,
)

BASE = TrainConfig(
    epochs=1,
    batch_size=4,
    learning_rate=1e-3,
    weight_decay=1e-4,
    seed=0,
    unet=UNetSpec(encoder="resnet18", encoder_weights=None),
    sample_images=1,
)


def train_patch(chip_id: str, index: int = 0) -> ManifestPatch:
    patch_id = f"{chip_id}_r{index}_c0"
    return ManifestPatch(patch_id, chip_id, "train", index, 0, f"{patch_id}_s1.npy", "x")


PATCHES = [train_patch(f"USA_{i}") for i in range(20)] + [
    train_patch("Mekong_1", i) for i in range(3)
]
RELEASED = frozenset({"Mekong_1"})


class TestCappedTrainPatches:
    def test_keeps_every_released_patch(self):
        sample = capped_train_patches(PATCHES, RELEASED, cap=8, seed=0)
        assert {p.patch_id for p in sample} >= {p.patch_id for p in PATCHES[20:]}

    def test_fills_up_to_the_cap_with_other_train_patches(self):
        assert len(capped_train_patches(PATCHES, RELEASED, cap=8, seed=0)) == 8

    def test_same_seed_same_sample(self):
        first = capped_train_patches(PATCHES, RELEASED, cap=8, seed=0)
        assert capped_train_patches(list(reversed(PATCHES)), RELEASED, cap=8, seed=0) == first

    def test_keeps_everything_under_the_cap(self):
        assert len(capped_train_patches(PATCHES, RELEASED, cap=100, seed=0)) == len(PATCHES)

    def test_refuses_when_released_patches_alone_exceed_the_cap(self):
        with pytest.raises(ValueError, match="3 released"):
            capped_train_patches(PATCHES, RELEASED, cap=2, seed=0)


@pytest.fixture(scope="module")
def fine_tuned(folder, tmp_path_factory):
    """Register a 1-epoch U-Net as v1, then fine-tune from it on a capped sample."""
    previous = mlflow.get_tracking_uri()
    store = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_registry_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_experiment("fine-tune")
    base_version = train_challenger(folder, BASE, "water_mask")
    warm_start = load_warm_start("water_mask", base_version)
    config = replace(BASE, epochs=2, learning_rate=1e-4, max_train_patches=6, freeze_batchnorm=True)
    version = train_challenger(
        folder, config, "water_mask", warm_start, version_tags=retrain_request_tags("a,b")
    )
    client = MlflowClient()
    run = client.get_run(client.get_model_version("water_mask", version).run_id)
    yield SimpleNamespace(
        client=client, run=run, version=version, warm_start=warm_start, base=base_version
    )
    mlflow.set_tracking_uri(previous)


def test_warm_start_is_the_registered_unet(fine_tuned):
    assert fine_tuned.warm_start.version == fine_tuned.base
    assert fine_tuned.warm_start.segmenter.spec.encoder == "resnet18"


def test_epoch_zero_is_the_warm_start_on_val(fine_tuned, folder):
    history = fine_tuned.client.get_metric_history(fine_tuned.run.info.run_id, "epoch_val_iou")
    epoch_zero = next(m for m in history if m.step == 0)
    val = PatchTensors.load(folder, PatchSplit.VAL)
    assert epoch_zero.value == pytest.approx(pooled_iou(fine_tuned.warm_start.segmenter, val))


def test_run_logs_the_warm_start_and_the_cap(fine_tuned):
    params = fine_tuned.run.data.params
    assert params["init_model_version"] == fine_tuned.base
    assert params["max_train_patches"] == "6"
    assert params["n_train_patches"] == "6"
    assert params["freeze_batchnorm"] == "True"


def test_version_is_tagged_and_set_as_challenger(fine_tuned):
    version = fine_tuned.client.get_model_version("water_mask", fine_tuned.version)
    assert version.tags[RETRAIN_REQUESTS_TAG] == "a,b"
    alias = fine_tuned.client.get_model_version_by_alias("water_mask", "challenger")
    assert str(alias.version) == fine_tuned.version


def batchnorm_tensors(module: torch.nn.Module, *names: str) -> dict[str, torch.Tensor]:
    """Copies of the named tensors (buffers or parameters) of every BatchNorm layer."""
    return {
        f"{layer_name}.{name}": getattr(layer, name).detach().clone()
        for layer_name, layer in module.named_modules()
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)
        for name in names
    }


def batchnorm_statistics(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return batchnorm_tensors(module, "running_mean", "running_var")


def batchnorm_weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return batchnorm_tensors(module, "weight", "bias")


class TestFreezeBatchnorm:
    """One epoch from warm start weights, with and without freezing BatchNorm."""

    @staticmethod
    def one_epoch(folder, freeze: bool) -> tuple[torch.nn.Module, torch.nn.Module]:
        torch.manual_seed(0)
        config = replace(BASE, freeze_batchnorm=freeze)
        warm = Trainer(config, steps_per_epoch=2).segmenter.module
        trainer = Trainer(config, steps_per_epoch=2)
        trainer.segmenter.module.load_state_dict(warm.state_dict())
        trainer.train_epoch(PatchTensors.load(folder, PatchSplit.TRAIN))
        return warm, trainer.segmenter.module

    def test_frozen_keeps_the_warm_start_statistics(self, folder):
        warm, tuned = self.one_epoch(folder, freeze=True)
        before, after = batchnorm_statistics(warm), batchnorm_statistics(tuned)
        assert before
        for name, value in before.items():
            assert torch.equal(after[name], value), name

    def test_frozen_still_trains_the_affine_parameters(self, folder):
        warm, tuned = self.one_epoch(folder, freeze=True)
        before, after = batchnorm_weights(warm), batchnorm_weights(tuned)
        assert before
        assert any(not torch.equal(after[name], value) for name, value in before.items())

    def test_unfrozen_updates_the_statistics(self, folder):
        warm, tuned = self.one_epoch(folder, freeze=False)
        before, after = batchnorm_statistics(warm), batchnorm_statistics(tuned)
        assert before
        assert all(not torch.equal(after[name], value) for name, value in before.items())

    def test_refused_without_a_warm_start(self, folder):
        with pytest.raises(ValueError, match="warm start"):
            train_unet(folder, replace(BASE, freeze_batchnorm=True), lambda *_: None)

    def test_refused_before_an_mlflow_run_starts(self, folder, monkeypatch):
        monkeypatch.setattr(mlflow, "start_run", pytest.fail)
        with pytest.raises(ValueError, match="warm start"):
            train_and_log(folder, replace(BASE, freeze_batchnorm=True), tags={})

    def test_off_by_default(self):
        assert BASE.params()["freeze_batchnorm"] == "False"


class TestRetrainRequestTags:
    def test_no_requests_no_tag(self):
        assert retrain_request_tags(None) == {}

    def test_tags_the_requests(self):
        assert retrain_request_tags("a,b") == {RETRAIN_REQUESTS_TAG: "a,b"}


class TestRepoFineTuneConfig:
    PATH = Path(__file__).parents[1] / "configs" / "fine_tune.yaml"

    def test_takes_the_unet_from_the_warm_start(self):
        config = load_train_config(self.PATH, unet=BASE.unet)
        assert (config.unet, config.max_train_patches) == (BASE.unet, 400)

    def test_freezes_batchnorm(self):
        assert load_train_config(self.PATH, unet=BASE.unet).freeze_batchnorm

    def test_refuses_without_a_unet(self):
        with pytest.raises(ValueError, match="U-Net spec"):
            load_train_config(self.PATH)
