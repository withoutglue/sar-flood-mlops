"""Train the U-Net Challenger on a Dataset version; select the epoch on val only."""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from sarflood.data.dataset_folder import DatasetFolder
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
        }


def load_train_config(path: Path) -> TrainConfig:
    raw = yaml.safe_load(path.read_text())
    unet = dict(raw["unet"])
    if "channels" in unet:
        unet["channels"] = tuple(unet["channels"])
    return TrainConfig(**{**raw, "unet": UNetSpec(**unet)})


@dataclass(frozen=True)
class PatchTensors:
    """Patches of one or more splits in memory: (N, 2, size, size) images, (N, size, size)
    int16 labels."""

    images: torch.Tensor
    labels: torch.Tensor

    @classmethod
    def load(cls, folder: DatasetFolder, *splits: str) -> "PatchTensors":
        pairs = [folder.load(patch) for patch in folder.patches(*splits)]
        if not pairs:
            raise ValueError(f"Dataset version {folder.manifest.name} has no {splits} Patches")
        images, labels = zip(*pairs, strict=True)
        return cls(torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels)))

    def __len__(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class TrainedUNet:
    segmenter: UNetSegmenter
    best_epoch: int


EpochCallback = Callable[[int, dict[str, float]], None]


def train_unet(folder: DatasetFolder, config: TrainConfig, on_epoch: EpochCallback) -> TrainedUNet:
    """Train for `config.epochs`; keep the epoch with the highest pooled IoU on val.

    Only the train and val splits are read: the Bolivia set and Test split never influence
    the model. `on_epoch(epoch, metrics)` gets the train loss and val IoU of every epoch.
    """
    torch.manual_seed(config.seed)
    train = PatchTensors.load(folder, PatchSplit.TRAIN)
    val = PatchTensors.load(folder, PatchSplit.VAL)
    trainer = _Trainer(config, steps_per_epoch=math.ceil(len(train) / config.batch_size))
    best = _BestEpoch()
    for epoch in range(1, config.epochs + 1):
        loss = trainer.train_epoch(train)
        val_iou = pooled_iou(trainer.segmenter, val)
        on_epoch(epoch, {"train_loss": loss, "val_iou": val_iou})
        best.update(epoch, val_iou, trainer.segmenter.module)
    trainer.segmenter.module.load_state_dict(best.state_dict)
    return TrainedUNet(trainer.segmenter, best.epoch)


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


class _Trainer:
    """A U-Net built from the config with its AdamW optimizer and per-step cosine schedule."""

    def __init__(self, config: TrainConfig, steps_per_epoch: int) -> None:
        self.segmenter = UNetSegmenter(config.unet.build_module(), config.unet)
        self._batch_size = config.batch_size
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
        self.segmenter.module.train()
        losses = [
            self._step(batch, train) for batch in torch.randperm(len(train)).split(self._batch_size)
        ]
        return float(np.mean(losses))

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
