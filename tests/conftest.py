"""Shared fixtures: a tiny Dataset version folder for the U-Net smoke tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sarflood.data.dataset_folder import DatasetFolder, DatasetManifest

SIZE = 64
SPLITS = {"train": 8, "val": 4, "bolivia": 2, "test": 2}
CONFIG_JSON = json.dumps({"chip_path": {"vv_clip_db": [-25, 0], "vh_clip_db": [-30, -5]}})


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


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    """Dataset version v1: random 64x64 Patches in every split."""
    root = tmp_path_factory.mktemp("patches")
    (root / "v").mkdir()
    rng = np.random.default_rng(0)
    rows = [
        fixture_patch(root, rng, split, i) for split, count in SPLITS.items() for i in range(count)
    ]
    version = SimpleNamespace(name="v1", dataset_version="fixture-id", config_json=CONFIG_JSON)
    DatasetManifest.from_rows(root, version, rows).write(root)
    return DatasetFolder.open(root, "v1")
