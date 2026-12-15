"""Train the U-Net Challenger on a Dataset version; select the epoch on val only.

Retraining fine-tunes instead: it starts from a trained U-Net's weights and, with
`max_train_patches`, trains on a capped sample that keeps every released Label batch Patch.
With `freeze_batchnorm` it keeps the warm start's BatchNorm running statistics.
"""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from sarflood.data.dataset_folder import DatasetFolder, ManifestPatch
from sarflood.data.splits import PatchSplit
from sarflood.evaluate import ConfusionCounts
from sarflood.models.unet import UNetSegmenter, UNetSpec
from sarflood.preprocess.chips import LABEL_NO_DATA, LABEL_WATER

DICE_SMOOTHING = 1.0


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    seed: int
    unet: UNetSpec
    sample_images: int  # how many val Patches the run draws as prediction images
    max_train_patches: int | None = None  # None = every train Patch
    freeze_batchnorm: bool = False  # keep the warm start's BatchNorm running statistics

    def params(self) -> dict:
        return {
            "model_type": "unet",
            "loss": "masked_bce_dice",
            "encoder": self.unet.encoder,
            "encoder_weights": str(self.unet.encoder_weights),
            "channels": "+".join(self.unet.channels),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "augmentation": "per-batch rot90 + horizontal flip",
            "optimizer": "AdamW, cosine decay per step",
            "max_train_patches": str(self.max_train_patches),
            "freeze_batchnorm": str(self.freeze_batchnorm),
        }


def load_train_config(path: Path, unet: UNetSpec | None = None) -> TrainConfig:
    """From YAML. A fine-tuning config has no `unet` section: pass the warm start's spec."""
    raw = yaml.safe_load(path.read_text())
    if ("unet" in raw) == (unet is not None):
        raise ValueError(f"{path}: give the U-Net spec in the config or as an argument, once")
    if unet is None:
        spec = dict(raw.pop("unet"))
        if "channels" in spec:
            spec["channels"] = tuple(spec["channels"])
        unet = UNetSpec(**spec)
    return TrainConfig(**raw, unet=unet)


@dataclass(frozen=True)
class PatchTensors:
    """Patches of one or more splits in memory: (N, 2, size, size) images, (N, size, size)
    int16 labels."""

    images: torch.Tensor
    labels: torch.Tensor

    @classmethod
    def load(cls, folder: DatasetFolder, *splits: str) -> "PatchTensors":
        patches = folder.patches(*splits)
        if not patches:
            raise ValueError(f"Dataset version {folder.manifest.name} has no {splits} Patches")
        return cls.of(folder, patches)

    @classmethod
    def of(cls, folder: DatasetFolder, patches: list[ManifestPatch]) -> "PatchTensors":
        images, labels = zip(*(folder.load(patch) for patch in patches), strict=True)
        return cls(torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels)))

    def __len__(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class TrainedUNet:
    segmenter: UNetSegmenter
    best_epoch: int  # 0 = the warm start, unchanged
    n_train_patches: int


EpochCallback = Callable[[int, dict[str, float]], None]


def train_unet(
    folder: DatasetFolder,
    config: TrainConfig,
    on_epoch: EpochCallback,
    warm_start: UNetSegmenter | None = None,
) -> TrainedUNet:
    """Train for `config.epochs`; keep the epoch with the highest pooled IoU on val.

    Only the train and val splits are read: the Bolivia set and Test split never influence
    the model. `on_epoch(epoch, metrics)` gets the train loss and val IoU of every epoch.
    From a warm start, training begins with its weights (left unchanged), and its val IoU is
    epoch 0: when no epoch beats it, the warm start is kept. `config.freeze_batchnorm` is
    refused without a warm start: there are no learned statistics to keep.
    """
    require_warm_start_if_frozen(config, warm_start is not None)
    torch.manual_seed(config.seed)
    train = PatchTensors.of(folder, _train_patches(folder, config))
    val = PatchTensors.load(folder, PatchSplit.VAL)
    trainer = Trainer(config, steps_per_epoch=math.ceil(len(train) / config.batch_size))
    best = _BestEpoch()
    if warm_start is not None:
        _require_same_network(warm_start.spec, config.unet)
        trainer.segmenter.module.load_state_dict(warm_start.module.state_dict())
        val_iou = pooled_iou(trainer.segmenter, val)
        on_epoch(0, {"val_iou": val_iou})
        best.update(0, val_iou, trainer.segmenter.module)
    for epoch in range(1, config.epochs + 1):
        loss = trainer.train_epoch(train)
        val_iou = pooled_iou(trainer.segmenter, val)
        on_epoch(epoch, {"train_loss": loss, "val_iou": val_iou})
        best.update(epoch, val_iou, trainer.segmenter.module)
    trainer.segmenter.module.load_state_dict(best.state_dict)
    return TrainedUNet(trainer.segmenter, best.epoch, len(train))


def require_warm_start_if_frozen(config: TrainConfig, has_warm_start: bool) -> None:
    """BatchNorm layers stay in eval mode while training (their affine weights still train),
    so a freeze keeps learned statistics: refused from ImageNet weights."""
    if config.freeze_batchnorm and not has_warm_start:
        raise ValueError("freeze_batchnorm needs a warm start")


def capped_train_patches(
    patches: list[ManifestPatch], released_chips: frozenset[str], cap: int, seed: int
) -> list[ManifestPatch]:
    """Every Patch of a released Label stream Chip, plus a seeded sample of the other train
    Patches up to `cap` in all; the same for the same Patches in any order."""
    ordered = sorted(patches, key=lambda patch: patch.patch_id)
    released = [patch for patch in ordered if patch.chip_id in released_chips]
    if len(released) > cap:
        raise ValueError(f"{len(released)} released Label stream Patches exceed the cap of {cap}")
    others = [patch for patch in ordered if patch.chip_id not in released_chips]
    room = min(cap - len(released), len(others))
    picked = np.random.default_rng(seed).choice(len(others), size=room, replace=False)
    sample = released + [others[index] for index in picked]
    return sorted(sample, key=lambda patch: patch.patch_id)


def _train_patches(folder: DatasetFolder, config: TrainConfig) -> list[ManifestPatch]:
    patches = folder.patches(PatchSplit.TRAIN)
    if config.max_train_patches is None:
        return patches
    released = folder.released_label_stream_chips
    return capped_train_patches(patches, released, config.max_train_patches, config.seed)


def _require_same_network(warm_start: UNetSpec, config: UNetSpec) -> None:
    if (warm_start.encoder, warm_start.channels) != (config.encoder, config.channels):
        raise ValueError(f"warm start {warm_start} differs from the config's U-Net {config}")


def pooled_iou(segmenter: UNetSegmenter, patches: PatchTensors) -> float:
    water = segmenter.predict_water(patches.images.numpy())
    labels = patches.labels.numpy()
    return ConfusionCounts.of(water.astype(np.uint8), labels).iou


def augment(images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same random flip and quarter turn for a batch's images and labels."""
    turns = int(torch.randint(4, ()))
    images, labels = images.rot90(turns, (-2, -1)), labels.rot90(turns, (-2, -1))
    if torch.rand(()) < 0.5:
        images, labels = images.flip(-1), labels.flip(-1)
    return images, labels


class Trainer:
    """A U-Net built from the config with its AdamW optimizer and per-step cosine schedule."""

    def __init__(self, config: TrainConfig, steps_per_epoch: int) -> None:
        self.segmenter = UNetSegmenter(config.unet.build_module(), config.unet)
        self._batch_size = config.batch_size
        self._freeze_batchnorm = config.freeze_batchnorm
        self._optimizer = torch.optim.AdamW(
            self.segmenter.module.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self._schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self._optimizer, T_max=config.epochs * steps_per_epoch
        )

    def train_epoch(self, train: PatchTensors) -> float:
        """One pass over the shuffled train Patches; the mean batch loss."""
        self._enter_train_mode()
        losses = [
            self._step(batch, train) for batch in torch.randperm(len(train)).split(self._batch_size)
        ]
        return float(np.mean(losses))

    def _enter_train_mode(self) -> None:
        module = self.segmenter.module
        module.train()
        if self._freeze_batchnorm:
            for layer in module.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()

    def _step(self, batch: torch.Tensor, train: PatchTensors) -> float:
        images, labels = augment(train.images[batch], train.labels[batch])
        loss = masked_bce_dice_loss(self.segmenter.logits(images), labels)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        self._schedule.step()
        return loss.item()


class _BestEpoch:
    """The epoch with the highest val IoU so far and a copy of its weights. An undefined
    IoU (no water predicted or labelled) ranks below every defined one."""

    def __init__(self) -> None:
        self.epoch, self.val_iou, self.state_dict = 0, -math.inf, {}

    def update(self, epoch: int, val_iou: float, module: torch.nn.Module) -> None:
        ranked = -math.inf if math.isnan(val_iou) else val_iou
        if ranked > self.val_iou or not self.state_dict:
            self.epoch, self.val_iou = epoch, ranked
            self.state_dict = copy.deepcopy(module.state_dict())


def masked_bce_dice_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """BCE plus soft Dice over the labelled pixels of a batch; label -1 adds nothing.

    Dice is pooled over the batch, like the pooled IoU the gate compares, so Patches with
    much water weigh more than in a per-Patch mean.
    """
    labelled = (labels != LABEL_NO_DATA).float()
    target = (labels == LABEL_WATER).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * labelled).sum() / labelled.sum().clamp(min=1)
    probability = torch.sigmoid(logits) * labelled
    overlap = (probability * target).sum()
    dice = 1 - (2 * overlap + DICE_SMOOTHING) / (probability.sum() + target.sum() + DICE_SMOOTHING)
    return bce + dice
