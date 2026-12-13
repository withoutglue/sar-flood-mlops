"""The ablation sweep: a grid of U-Net training variants over Dataset version (one Patch size
each), encoder and input channels, all logged to one experiment under one sweep name.

Variant `i` is the i-th combination of the grid factors in the order dataset_version,
encoder, channels (channels vary fastest), so a Slurm array index names one variant.
Every other training setting comes from the base config. Selecting the best variant on val
and registering it as `@challenger` is a separate step (`select_sweep_challenger`).
"""

import itertools
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from sarflood.train import TrainConfig, load_train_config


@dataclass(frozen=True)
class SweepVariant:
    index: int
    dataset_version_name: str
    config: TrainConfig


@dataclass(frozen=True)
class SweepConfig:
    name: str
    variants: tuple[SweepVariant, ...]

    def variant(self, index: int) -> SweepVariant:
        if not 0 <= index < len(self.variants):
            raise IndexError(
                f"variant {index}: sweep {self.name} has {len(self.variants)} variants"
            )
        return self.variants[index]


def load_sweep_config(path: Path) -> SweepConfig:
    """`base_config` is relative to the sweep file."""
    raw = yaml.safe_load(path.read_text())
    base = load_train_config(path.parent / raw["base_config"])
    grid = raw["grid"]
    combinations = itertools.product(grid["dataset_version"], grid["encoder"], grid["channels"])
    variants = tuple(
        SweepVariant(index, str(version), _with_unet(base, encoder, tuple(channels)))
        for index, (version, encoder, channels) in enumerate(combinations)
    )
    return SweepConfig(str(raw["name"]), variants)


def _with_unet(base: TrainConfig, encoder: str, channels: tuple[str, ...]) -> TrainConfig:
    return replace(base, unet=replace(base.unet, encoder=encoder, channels=channels))
