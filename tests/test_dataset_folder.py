"""A Dataset version as a folder: the manifest written next to the Patch files, read back
wherever the folder was copied (Volume, laptop, Roihu)."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from sarflood.data.dataset_folder import DatasetFolder, DatasetManifest
from sarflood.preprocess.chips import ChipPathConfig

VERSION_ID = "abc123"
CONFIG_JSON = json.dumps({"chip_path": {"vv_clip_db": [-25, 0], "vh_clip_db": [-30, -5]}})


def write_patch(root, patch_id, value):
    directory = root / VERSION_ID
    directory.mkdir(parents=True, exist_ok=True)
    s1, label = directory / f"{patch_id}_s1.npy", directory / f"{patch_id}_label.npy"
    np.save(s1, np.full((2, 4, 4), value, dtype=np.float32))
    np.save(label, np.full((4, 4), 1, dtype=np.int16))
    return SimpleNamespace(
        patch_id=patch_id,
        chip_id=patch_id.split("_r")[0],
        split="train" if value < 0.5 else "val",
        row_off=0,
        col_off=0,
        s1_path=str(s1),
        label_path=str(label),
    )


@pytest.fixture
def volume(tmp_path):
    root = tmp_path / "Volumes" / "patches"
    rows = [write_patch(root, "Ghana_1_r0_c0", 0.2), write_patch(root, "Spain_2_r0_c0", 0.7)]
    version = SimpleNamespace(name="v1", dataset_version=VERSION_ID, config_json=CONFIG_JSON)
    DatasetManifest.from_rows(root, version, rows).write(root)
    return root


def test_a_copied_folder_reads_the_same_patches(volume, tmp_path):
    laptop = tmp_path / "laptop" / "patches"
    shutil.copytree(volume, laptop)

    folder = DatasetFolder.open(laptop, "v1")

    assert folder.manifest.dataset_version == VERSION_ID
    assert folder.chip_path == ChipPathConfig(vv_clip_db=(-25, 0), vh_clip_db=(-30, -5))
    (train,) = folder.patches("train")
    image, label = folder.load(train)
    assert train.chip_id == "Ghana_1"
    assert image.shape == (2, 4, 4) and float(image[0, 0, 0]) == pytest.approx(0.2)
    assert label.dtype == np.int16
    assert [p.patch_id for p in folder.patches("train", "val")] == [
        "Ghana_1_r0_c0",
        "Spain_2_r0_c0",
    ]


def test_rewriting_an_identical_manifest_is_allowed(volume):
    DatasetFolder.open(volume, "v1").manifest.write(volume)


def test_a_different_manifest_under_the_same_name_is_refused(volume):
    manifest = DatasetFolder.open(volume, "v1").manifest
    changed = DatasetManifest(manifest.name, "other", manifest.config_json, manifest.patches)
    with pytest.raises(FileExistsError, match="v1"):
        changed.write(volume)


def test_unknown_name_says_where_it_looked(volume):
    with pytest.raises(FileNotFoundError, match="v9"):
        DatasetFolder.open(volume, "v9")
