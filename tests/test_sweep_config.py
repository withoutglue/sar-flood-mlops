"""The ablation grid: one Slurm array index per variant, each a full training config."""

import textwrap
from dataclasses import replace
from pathlib import Path

import pytest

from sarflood.data.dataset_version import load_dataset_config
from sarflood.sweep import load_sweep_config
from sarflood.train import load_train_config

CONFIGS = Path(__file__).parents[1] / "configs"

BASE = """
epochs: 30
batch_size: 16
learning_rate: 0.001
weight_decay: 0.0001
seed: 0
unet:
  encoder: resnet18
  encoder_weights: imagenet
sample_images: 6
"""

SWEEP = """
name: ablation-test
base_config: unet.yaml
grid:
  dataset_version: [v1, v2]
  encoder: [resnet18, mobilenet_v2, efficientnet-b0]
  channels: [[vv, vh], [vh], [vv]]
"""


@pytest.fixture
def sweep(tmp_path):
    (tmp_path / "unet.yaml").write_text(BASE)
    (tmp_path / "sweep.yaml").write_text(textwrap.dedent(SWEEP))
    return load_sweep_config(tmp_path / "sweep.yaml")


def test_the_grid_is_the_full_product_of_its_factors(sweep):
    assert sweep.name == "ablation-test"
    assert len(sweep.variants) == 18
    assert [v.index for v in sweep.variants] == list(range(18))


def test_variant_zero_is_the_base_config(sweep):
    variant = sweep.variant(0)
    assert variant.dataset_version_name == "v1"
    assert variant.config.unet.encoder == "resnet18"
    assert variant.config.unet.channels == ("vv", "vh")
    assert variant.config.epochs == 30
    assert variant.config.unet.encoder_weights == "imagenet"


def test_channels_vary_fastest_then_encoder_then_dataset_version(sweep):
    assert sweep.variant(1).config.unet.channels == ("vh",)
    assert sweep.variant(3).config.unet.encoder == "mobilenet_v2"
    assert sweep.variant(3).config.unet.channels == ("vv", "vh")
    last = sweep.variant(17)
    assert (last.dataset_version_name, last.config.unet.encoder, last.config.unet.channels) == (
        "v2",
        "efficientnet-b0",
        ("vv",),
    )


def test_an_index_outside_the_grid_is_refused(sweep):
    with pytest.raises(IndexError, match="18 variants"):
        sweep.variant(18)


def test_the_repo_sweep_starts_from_the_ticket_11_config():
    sweep = load_sweep_config(CONFIGS / "sweep.yaml")
    assert len(sweep.variants) == 18
    assert sweep.variant(0).config == load_train_config(CONFIGS / "unet.yaml")


def test_the_128_dataset_config_differs_from_v1_only_in_patch_size():
    v1 = load_dataset_config(CONFIGS / "dataset.yaml")
    p128 = load_dataset_config(CONFIGS / "dataset_p128.yaml")
    assert p128.patch_size == 128
    assert replace(p128, patch_size=v1.patch_size) == v1
