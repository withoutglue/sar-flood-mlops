"""Sweep smoke: variants train and log through the ticket-11 code without registering; the
select step registers the best-on-val variant as `@challenger`. Local sqlite MLflow, one
epoch, random-init encoders."""

from dataclasses import replace
from types import SimpleNamespace

import mlflow
import pytest
from mlflow import MlflowClient

from sarflood.challenger import select_sweep_challenger, train_sweep_variant
from sarflood.models.unet import UNetSpec
from sarflood.sweep import SweepConfig, SweepVariant
from sarflood.train import TrainConfig

BASE = TrainConfig(
    epochs=1,
    batch_size=4,
    learning_rate=1e-3,
    weight_decay=1e-4,
    seed=0,
    unet=UNetSpec(encoder="resnet18", encoder_weights=None),
    sample_images=1,
)
CHANNEL_SETS = [("vv", "vh"), ("vh",), ("vv",)]
VARIANTS = tuple(
    SweepVariant(i, "v1", replace(BASE, unet=replace(BASE.unet, channels=channels)))
    for i, channels in enumerate(CHANNEL_SETS)
)
TWO_VARIANTS = SweepConfig("smoke-sweep", VARIANTS[:2])


@pytest.fixture(scope="module")
def swept(folder, tmp_path_factory):
    """Variants 0 and 1 trained, then variant 1 trained again (a rerun after a failure)."""
    previous = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    store = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_registry_uri(f"sqlite:///{store / 'mlflow.db'}")
    experiment_id = mlflow.set_experiment("sweep").experiment_id
    first_runs = [
        train_sweep_variant(folder, variant, TWO_VARIANTS.name) for variant in VARIANTS[:2]
    ]
    rerun = train_sweep_variant(folder, VARIANTS[1], TWO_VARIANTS.name)
    client = MlflowClient()
    yield SimpleNamespace(
        client=client,
        experiment_id=experiment_id,
        latest={0: first_runs[0], 1: rerun},
        superseded=first_runs[1],
        versions_before_selection=client.search_model_versions(),
    )
    mlflow.set_tracking_uri(previous[0])
    mlflow.set_registry_uri(previous[1])


def test_variant_runs_are_tagged_and_register_nothing(swept):
    assert swept.versions_before_selection == []
    run = swept.client.get_run(swept.latest[1])
    assert run.data.tags["sweep"] == "smoke-sweep"
    assert run.data.tags["sweep_variant"] == "1"
    assert run.data.tags["dataset_version"] == "fixture-id"
    assert run.data.params["channels"] == "vh"


def test_the_best_latest_variant_on_val_becomes_challenger(swept):
    version = select_sweep_challenger(swept.experiment_id, TWO_VARIANTS, "sweep_model")
    val_iou = {
        run_id: swept.client.get_run(run_id).data.metrics["val_iou"]
        for run_id in swept.latest.values()
    }
    challenger = swept.client.get_model_version_by_alias("sweep_model", "challenger")
    assert str(challenger.version) == version
    assert challenger.run_id == max(val_iou, key=val_iou.get)
    assert challenger.run_id != swept.superseded
    model = mlflow.pyfunc.load_model("models:/sweep_model@challenger")
    assert model.unwrap_python_model().segmenter.spec.channels in CHANNEL_SETS[:2]


def test_a_sweep_with_unfinished_variants_is_refused(swept):
    three = SweepConfig("smoke-sweep", VARIANTS)
    with pytest.raises(ValueError, match=r"variants \[2\]"):
        select_sweep_challenger(swept.experiment_id, three, "refused_model")


def test_runs_of_an_edited_grid_under_the_same_sweep_name_are_refused(swept):
    edited = SweepConfig("smoke-sweep", (VARIANTS[0], replace(VARIANTS[2], index=1)))
    with pytest.raises(ValueError, match="variant 1"):
        select_sweep_challenger(swept.experiment_id, edited, "edited_model")
