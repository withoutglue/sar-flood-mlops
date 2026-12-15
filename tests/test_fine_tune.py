"""Fine-tuning for retraining: a capped train sample that keeps every released Label batch
Patch, and a run that starts from a registered U-Net's weights. Uses a local sqlite tracking
store and a random-init encoder, like the smoke-training test."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
from mlflow import MlflowClient

from sarflood.challenger import load_warm_start, train_challenger
from sarflood.data.dataset_folder import ManifestPatch
from sarflood.data.splits import PatchSplit
from sarflood.models.unet import UNetSpec
from sarflood.retraining import RETRAIN_REQUESTS_TAG
from sarflood.train import (
    PatchTensors,
    TrainConfig,
    capped_train_patches,
    load_train_config,
    pooled_iou,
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
    config = replace(BASE, epochs=2, learning_rate=1e-4, max_train_patches=6)
    version = train_challenger(
        folder, config, "water_mask", warm_start, version_tags={RETRAIN_REQUESTS_TAG: "a,b"}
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


def test_version_is_tagged_and_set_as_challenger(fine_tuned):
    version = fine_tuned.client.get_model_version("water_mask", fine_tuned.version)
    assert version.tags[RETRAIN_REQUESTS_TAG] == "a,b"
    alias = fine_tuned.client.get_model_version_by_alias("water_mask", "challenger")
    assert str(alias.version) == fine_tuned.version


class TestRepoFineTuneConfig:
    PATH = Path(__file__).parents[1] / "configs" / "fine_tune.yaml"

    def test_takes_the_unet_from_the_warm_start(self):
        config = load_train_config(self.PATH, unet=BASE.unet)
        assert (config.unet, config.max_train_patches) == (BASE.unet, 400)

    def test_refuses_without_a_unet(self):
        with pytest.raises(ValueError, match="U-Net spec"):
            load_train_config(self.PATH)
