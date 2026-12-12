"""Train a U-Net on a Dataset version folder, log it like the Baseline, register `@challenger`.

The run holds: the Dataset version ID (tag and param), its config and manifest, the training
params, train loss and val IoU per epoch, the selected epoch, per-Chip scores of the selected
model on val, the Bolivia set and the Test split, the Drift reference, sample prediction
images of val Patches and the pyfunc (Chip path inside, signature). Selection uses val only;
the Bolivia and Test scores are reported, as for the Baseline, and judged by the gate.
"""

from collections.abc import Iterator

import mlflow
import numpy as np
from mlflow import MlflowClient

from sarflood.data.dataset_folder import DatasetFolder, ManifestPatch
from sarflood.data.splits import PatchSplit
from sarflood.drift_reference import ARTIFACT_NAME as DRIFT_REFERENCE_ARTIFACT
from sarflood.drift_reference import BackscatterHistogram
from sarflood.evaluate import PatchPrediction, score_chips
from sarflood.models.pyfunc import WaterMaskModel, pyfunc_spec
from sarflood.models.unet import UNetSegmenter
from sarflood.preprocess.chips import CHANNELS, LABEL_NO_DATA, LABEL_WATER
from sarflood.registry import CHALLENGER
from sarflood.run_logging import log_dataset, log_scores
from sarflood.train import TrainConfig, train_unet

SCORED_SPLITS = (PatchSplit.VAL, PatchSplit.BOLIVIA, PatchSplit.TEST)
SIGNATURE_SAMPLE = np.full((1, len(CHANNELS), 64, 64), -15.0, dtype=np.float32)  # dB
VH = CHANNELS.index("vh")
GREY = 128


def train_challenger(folder: DatasetFolder, config: TrainConfig, model_name: str) -> str:
    """Train, log and register one U-Net; set it as `@challenger`. Returns its version."""
    with mlflow.start_run(run_name=f"unet-{config.unet.encoder}-{folder.manifest.name}"):
        log_dataset(folder.manifest)
        mlflow.log_params({**config.params(), "patch_size": folder.patch_size})
        trained = train_unet(folder, config, log_epoch)
        mlflow.log_params({"best_epoch": trained.best_epoch})
        log_scores(score_chips(predict_patches(trained.segmenter, folder)))
        drift_reference = BackscatterHistogram.of_patches(_loaded(folder, PatchSplit.TRAIN))
        mlflow.log_dict(drift_reference.to_dict(), DRIFT_REFERENCE_ARTIFACT)
        log_sample_images(trained.segmenter, folder, config.sample_images)
        model = WaterMaskModel(trained.segmenter, folder.chip_path)
        info = mlflow.pyfunc.log_model(
            name="model", registered_model_name=model_name, **pyfunc_spec(model, SIGNATURE_SAMPLE)
        )
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(model_name, CHALLENGER, version)
    print(f"{model_name} v{version} (best epoch {trained.best_epoch}) set as @{CHALLENGER}")
    return version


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
