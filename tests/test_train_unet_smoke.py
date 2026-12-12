"""Smoke training: a few epochs on fixture Patches finish, log to MLflow and register the
model as `@challenger`. Uses a local sqlite tracking store and a random-init encoder."""

import json
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from sarflood.challenger import train_challenger
from sarflood.data.dataset_folder import DatasetFolder, DatasetManifest
from sarflood.models.unet import UNetSpec
from sarflood.train import TrainConfig

SIZE = 64
SPLITS = {"train": 8, "val": 4, "bolivia": 2, "test": 2}
CONFIG_JSON = json.dumps({"chip_path": {"vv_clip_db": [-25, 0], "vh_clip_db": [-30, -5]}})
EPOCHS = 3


def fixture_patch(root, rng, split, index):
    """VH below 0.3 is water, as in real backscatter; a corner is unlabelled."""
    patch_id = f"{split}{index}_r0_c0"
    image = rng.random((2, SIZE, SIZE), dtype=np.float32)
    label = (image[1] < 0.3).astype(np.int16)
    label[:8, :8] = -1
    np.save(root / "v" / f"{patch_id}_s1.npy", image)
    np.save(root / "v" / f"{patch_id}_label.npy", label)
    return SimpleNamespace(
        patch_id=patch_id,
        chip_id=f"{split}{index}",
        split=split,
        row_off=0,
        col_off=0,
        s1_path=str(root / "v" / f"{patch_id}_s1.npy"),
        label_path=str(root / "v" / f"{patch_id}_label.npy"),
    )


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("patches")
    (root / "v").mkdir()
    rng = np.random.default_rng(0)
    rows = [
        fixture_patch(root, rng, split, i) for split, count in SPLITS.items() for i in range(count)
    ]
    version = SimpleNamespace(name="v1", dataset_version="fixture-id", config_json=CONFIG_JSON)
    DatasetManifest.from_rows(root, version, rows).write(root)
    return DatasetFolder.open(root, "v1")


@pytest.fixture(scope="module")
def logged(folder, tmp_path_factory):
    previous = mlflow.get_tracking_uri()
    store = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_registry_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_experiment("smoke")
    config = TrainConfig(
        epochs=EPOCHS,
        batch_size=4,
        learning_rate=1e-3,
        weight_decay=1e-4,
        seed=0,
        unet=UNetSpec(encoder="resnet18", encoder_weights=None),
        sample_images=2,
    )
    version = train_challenger(folder, config, "water_mask")
    client = MlflowClient()
    run = client.get_run(client.get_model_version("water_mask", version).run_id)
    yield SimpleNamespace(client=client, run=run, version=version)
    mlflow.set_tracking_uri(previous)


def artifacts(client, run_id, path=""):
    found = []
    for item in client.list_artifacts(run_id, path):
        found.extend(artifacts(client, run_id, item.path) if item.is_dir else [item.path])
    return found


def test_registered_as_challenger(logged):
    alias = logged.client.get_model_version_by_alias("water_mask", "challenger")
    assert alias.version == logged.version


def test_run_records_the_dataset_version_and_params(logged):
    assert logged.run.data.tags["dataset_version"] == "fixture-id"
    params = logged.run.data.params
    assert params["model_type"] == "unet"
    assert params["encoder"] == "resnet18"
    assert params["epochs"] == str(EPOCHS)
    assert params["patch_size"] == str(SIZE)


def test_best_epoch_is_the_one_with_the_highest_val_iou(logged):
    history = logged.client.get_metric_history(logged.run.info.run_id, "epoch_val_iou")
    assert [m.step for m in history] == list(range(1, EPOCHS + 1))
    best = max(history, key=lambda m: m.value)
    assert int(logged.run.data.params["best_epoch"]) == best.step
    assert logged.run.data.metrics["val_iou"] == pytest.approx(best.value)


def test_selected_model_is_scored_on_every_split(logged):
    metrics = logged.run.data.metrics
    for split in ("val", "bolivia", "test"):
        assert f"{split}_iou" in metrics


def test_run_logs_manifest_drift_reference_and_samples(logged):
    paths = artifacts(logged.client, logged.run.info.run_id)
    assert "dataset/manifest.json" in paths
    assert "drift_reference.json" in paths
    assert len([p for p in paths if p.startswith("samples/") and p.endswith(".png")]) == 2


def test_registered_model_loads_and_predicts_a_chip(logged):
    model = mlflow.pyfunc.load_model("models:/water_mask@challenger")
    db = np.full((1, 2, 512, 512), -15.0, dtype=np.float32)
    assert model.predict(db).shape == (1, 512, 512)
