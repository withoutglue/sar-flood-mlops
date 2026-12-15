"""Train a U-Net on a Dataset version folder, log it like the Baseline, register `@challenger`.

The run holds: the Dataset version ID (tag and param), its config and manifest, the training
params, train loss and val IoU per epoch, the selected epoch, per-Chip scores of the selected
model on val, the Bolivia set and the Test split, the Drift reference, sample prediction
images of val Patches and the pyfunc (Chip path inside, signature). Selection uses val only;
the Bolivia and Test scores are reported, as for the Baseline, and judged by the gate.

A sweep variant (Ablation sweep) is logged the same way, tagged with its sweep and variant index,
and not registered: `select_sweep_challenger` later registers the variant with the best val
pooled IoU and sets it as `@challenger`.

Retraining fine-tunes from a warm start, a registered U-Net version (`load_warm_start`): the
run logs it as `init_model_version`, and the new version is tagged with the retrain requests
it answers.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

import mlflow
import numpy as np
from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.models.model import ModelInfo

from sarflood.data.dataset_folder import DatasetFolder, ManifestPatch
from sarflood.data.splits import PatchSplit
from sarflood.drift_reference import ARTIFACT_NAME as DRIFT_REFERENCE_ARTIFACT
from sarflood.drift_reference import BackscatterHistogram
from sarflood.evaluate import PatchPrediction, score_chips
from sarflood.models.pyfunc import WaterMaskModel, pyfunc_spec
from sarflood.models.unet import UNetSegmenter, UNetSpec
from sarflood.preprocess.chips import CHANNELS, LABEL_NO_DATA, LABEL_WATER
from sarflood.registry import CHALLENGER
from sarflood.run_logging import log_dataset, log_scores
from sarflood.sweep import SweepConfig, SweepVariant
from sarflood.train import TrainConfig, require_warm_start_if_frozen, train_unet

SCORED_SPLITS = (PatchSplit.VAL, PatchSplit.BOLIVIA, PatchSplit.TEST)
SIGNATURE_SAMPLE = np.full((1, len(CHANNELS), 64, 64), -15.0, dtype=np.float32)  # dB
VH = CHANNELS.index("vh")
GREY = 128
SWEEP_TAG = "sweep"
SWEEP_VARIANT_TAG = "sweep_variant"
MODEL_URI_TAG = "model_uri"  # the run's logged pyfunc, registered if the variant is selected
SELECTION_METRIC = "val_iou"


@dataclass(frozen=True)
class WarmStart:
    version: str  # the registered version the weights come from
    segmenter: UNetSegmenter


def load_warm_start(model_name: str, version: str) -> WarmStart:
    """The U-Net of one registered version. Refuses a model without weights (the Baseline)."""
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}").unwrap_python_model()
    segmenter = getattr(model, "segmenter", None)
    if not isinstance(segmenter, UNetSegmenter):
        raise ValueError(f"{model_name} v{version} is not a U-Net: nothing to fine-tune")
    return WarmStart(version, segmenter)


def fine_tune_spec(warm_start: WarmStart) -> UNetSpec:
    """The warm start's network, built without downloading pretrained weights."""
    return replace(warm_start.segmenter.spec, encoder_weights=None)


def train_challenger(
    folder: DatasetFolder,
    config: TrainConfig,
    model_name: str,
    warm_start: WarmStart | None = None,
    version_tags: dict[str, str] | None = None,
) -> str:
    """Train, log and register one U-Net; set it as `@challenger`. Returns its version.

    From a warm start, `config.unet` must have the warm start's encoder and channels.
    """
    logged = train_and_log(folder, config, tags={}, warm_start=warm_start)
    version = register_challenger(logged.model_uri, model_name)
    for key, value in (version_tags or {}).items():
        MlflowClient().set_model_version_tag(model_name, version, key, value)
    return version


def train_sweep_variant(folder: DatasetFolder, variant: SweepVariant, sweep_name: str) -> str:
    """Train and log one sweep variant without registering it. Returns its run ID."""
    tags = {SWEEP_TAG: sweep_name, SWEEP_VARIANT_TAG: str(variant.index)}
    return train_and_log(folder, variant.config, tags).run_id


def train_and_log(
    folder: DatasetFolder,
    config: TrainConfig,
    tags: dict[str, str],
    warm_start: WarmStart | None = None,
) -> ModelInfo:
    """One MLflow run: train, score and log the U-Net (unregistered)."""
    require_warm_start_if_frozen(config, warm_start is not None)  # before the run starts
    channels = "+".join(config.unet.channels)
    with mlflow.start_run(run_name=f"unet-{config.unet.encoder}-{channels}-{folder.manifest.name}"):
        mlflow.set_tags(tags)
        log_dataset(folder.manifest)
        init_version, init = (
            (warm_start.version, warm_start.segmenter) if warm_start else ("none", None)
        )
        mlflow.log_params(
            {**config.params(), "patch_size": folder.patch_size, "init_model_version": init_version}
        )
        trained = train_unet(folder, config, log_epoch, init)
        mlflow.log_params(
            {"best_epoch": trained.best_epoch, "n_train_patches": trained.n_train_patches}
        )
        log_scores(score_chips(predict_patches(trained.segmenter, folder)))
        drift_reference = BackscatterHistogram.of_patches(_loaded(folder, PatchSplit.TRAIN))
        mlflow.log_dict(drift_reference.to_dict(), DRIFT_REFERENCE_ARTIFACT)
        log_sample_images(trained.segmenter, folder, config.sample_images)
        model = WaterMaskModel(trained.segmenter, folder.chip_path)
        info = mlflow.pyfunc.log_model(name="model", **pyfunc_spec(model, SIGNATURE_SAMPLE))
        mlflow.set_tag(MODEL_URI_TAG, info.model_uri)
    print(f"best epoch {trained.best_epoch}; model logged at {info.model_uri}")
    return info


def register_challenger(model_uri: str, model_name: str) -> str:
    version = mlflow.register_model(model_uri, model_name).version
    MlflowClient().set_registered_model_alias(model_name, CHALLENGER, version)
    print(f"{model_name} v{version} set as @{CHALLENGER}")
    return str(version)


def select_sweep_challenger(experiment_id: str, sweep: SweepConfig, model_name: str) -> str:
    """Register the sweep variant with the best val pooled IoU and set it as `@challenger`.

    Each variant counts with its latest finished run, so a rerun replaces a run it repeats.
    Refuses while any variant has no finished run, and when a run's encoder, channels or
    Dataset version differ from its variant (the grid was edited under the same sweep name).
    An undefined val IoU ranks last; a tie goes to the lower variant index.
    """
    runs = _variant_runs(experiment_id, sweep)
    for run in runs:
        print(f"variant {run.variant}: {run.name} {SELECTION_METRIC} {run.val_iou:.4f}")
    best = max(runs, key=lambda run: _ranked(run.val_iou))
    print(f"selected variant {best.variant} (run {best.run_id})")
    version = register_challenger(best.model_uri, model_name)
    client = MlflowClient()
    client.set_model_version_tag(model_name, version, SWEEP_TAG, sweep.name)
    client.set_model_version_tag(model_name, version, SWEEP_VARIANT_TAG, str(best.variant))
    return version


@dataclass(frozen=True)
class _VariantRun:
    variant: int
    run_id: str
    name: str
    val_iou: float
    model_uri: str


def _variant_runs(experiment_id: str, sweep: SweepConfig) -> list[_VariantRun]:
    """The latest finished run of every variant, in variant order, checked against it."""
    latest = _latest_finished_runs(experiment_id, sweep.name)
    missing = [variant.index for variant in sweep.variants if variant.index not in latest]
    if missing:
        raise ValueError(f"sweep {sweep.name}: no finished run for variants {missing}")
    for variant in sweep.variants:
        _require_run_of(variant, latest[variant.index])
    return [
        _VariantRun(
            variant=variant.index,
            run_id=run.info.run_id,
            name=run.info.run_name,
            val_iou=run.data.metrics.get(SELECTION_METRIC, math.nan),
            model_uri=run.data.tags[MODEL_URI_TAG],
        )
        for variant, run in ((v, latest[v.index]) for v in sweep.variants)
    ]


def _latest_finished_runs(experiment_id: str, sweep_name: str) -> dict[int, Run]:
    runs = MlflowClient().search_runs(
        [experiment_id],
        filter_string=f"tags.{SWEEP_TAG} = '{sweep_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    latest: dict[int, Run] = {}
    for run in runs:
        latest.setdefault(int(run.data.tags[SWEEP_VARIANT_TAG]), run)
    return latest


def _require_run_of(variant: SweepVariant, run: Run) -> None:
    params = variant.config.params()
    expected = {
        "encoder": params["encoder"],
        "channels": params["channels"],
        "dataset_name": variant.dataset_version_name,
    }
    logged = {key: run.data.params.get(key) for key in expected}
    if logged != expected:
        raise ValueError(
            f"variant {variant.index}: run {run.info.run_id} has {logged}, the grid {expected}; "
            "rename the sweep after editing its grid"
        )


def _ranked(value: float) -> float:
    return -math.inf if math.isnan(value) else value


def log_epoch(epoch: int, metrics: dict[str, float]) -> None:
    mlflow.log_metrics({f"epoch_{name}": value for name, value in metrics.items()}, step=epoch)
    print(f"epoch {epoch}: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))


def predict_patches(segmenter: UNetSegmenter, folder: DatasetFolder) -> Iterator[PatchPrediction]:
    for patch, (image, label) in zip(
        folder.patches(*SCORED_SPLITS), _loaded(folder, *SCORED_SPLITS), strict=True
    ):
        water = segmenter.predict_water(image[None])[0]
        yield PatchPrediction(patch.chip_id, patch.split, water.astype(np.uint8), label)


def log_sample_images(segmenter: UNetSegmenter, folder: DatasetFolder, count: int) -> None:
    """The val Patches with the most labelled water: VH | label | prediction, side by side."""
    for patch in _wettest(folder, PatchSplit.VAL, count):
        image, label = folder.load(patch)
        water = segmenter.predict_water(image[None])[0]
        mlflow.log_image(sample_panel(image, label, water), f"samples/{patch.patch_id}.png")


def sample_panel(image: np.ndarray, label: np.ndarray, water: np.ndarray) -> np.ndarray:
    """(rows, 3 * cols, 3) uint8: VH in grey, label (white water, grey unlabelled), prediction
    (white water)."""
    vh = (np.clip(image[VH], 0, 1) * 255).astype(np.uint8)
    label_panel = np.where(label == LABEL_WATER, 255, np.where(label == LABEL_NO_DATA, GREY, 0))
    panel = np.concatenate([vh, label_panel.astype(np.uint8), water.astype(np.uint8) * 255], 1)
    return np.repeat(panel[..., None], 3, axis=-1)


def _wettest(folder: DatasetFolder, split: str, count: int) -> list[ManifestPatch]:
    patches = folder.patches(split)
    water = [int((label == LABEL_WATER).sum()) for _, label in _loaded(folder, split)]
    order = sorted(range(len(patches)), key=lambda i: (-water[i], patches[i].patch_id))
    return [patches[i] for i in order[:count]]


def _loaded(folder: DatasetFolder, *splits: str) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    return (folder.load(patch) for patch in folder.patches(*splits))
