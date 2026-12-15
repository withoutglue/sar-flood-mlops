import re
from dataclasses import replace
from pathlib import Path

from sarflood.data.dataset_version import (
    DatasetConfig,
    ManifestEntry,
    dataset_config_from_json,
    dataset_version_id,
    load_chip_path_config,
    load_dataset_config,
)
from sarflood.data.splits import SplitConfig
from sarflood.preprocess.chips import ChipPathConfig

REPO_CONFIG = Path(__file__).parents[1] / "configs" / "dataset.yaml"

CONFIG = DatasetConfig(
    chip_path=ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0)),
    splits=SplitConfig(
        val_events=frozenset({"Spain", "Sri-Lanka"}),
        label_stream_events=frozenset({"Mekong", "Somalia"}),
        excluded_chips=frozenset({"Paraguay_34417"}),
    ),
    patch_size=256,
    min_valid_fraction=0.1,
)

MANIFEST = [
    ManifestEntry("USA_1_r0_c0", "USA_1", "train", 0, 0),
    ManifestEntry("USA_1_r0_c256", "USA_1", "train", 0, 256),
    ManifestEntry("Spain_1_r0_c0", "Spain_1", "val", 0, 0),
]


class TestDatasetVersionId:
    def test_is_a_sha256_hex_digest(self):
        assert re.fullmatch(r"[0-9a-f]{64}", dataset_version_id(MANIFEST, CONFIG))

    def test_same_input_gives_the_same_id(self):
        assert dataset_version_id(MANIFEST, CONFIG) == dataset_version_id(list(MANIFEST), CONFIG)

    def test_does_not_depend_on_manifest_order(self):
        reordered = list(reversed(MANIFEST))
        assert dataset_version_id(reordered, CONFIG) == dataset_version_id(MANIFEST, CONFIG)

    def test_changes_when_a_patch_changes_split(self):
        moved = [*MANIFEST[:2], replace(MANIFEST[2], split="train")]
        assert dataset_version_id(moved, CONFIG) != dataset_version_id(MANIFEST, CONFIG)

    def test_changes_when_the_chip_path_config_changes(self):
        clipped = replace(
            CONFIG, chip_path=ChipPathConfig(vv_clip_db=(-24.0, 0.0), vh_clip_db=(-30.0, -5.0))
        )
        assert dataset_version_id(MANIFEST, clipped) != dataset_version_id(MANIFEST, CONFIG)

    def test_changes_when_the_min_valid_fraction_changes(self):
        stricter = replace(CONFIG, min_valid_fraction=0.2)
        assert dataset_version_id(MANIFEST, stricter) != dataset_version_id(MANIFEST, CONFIG)

    def test_does_not_depend_on_the_order_events_are_listed(self):
        events = replace(CONFIG.splits, label_stream_events=frozenset(["Somalia", "Mekong"]))
        assert dataset_version_id(MANIFEST, replace(CONFIG, splits=events)) == (
            dataset_version_id(MANIFEST, CONFIG)
        )


class TestLoadDatasetConfig:
    def test_repo_config_loads(self):
        config = load_dataset_config(REPO_CONFIG)
        assert config.chip_path == ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0))
        assert config.splits.label_stream_events == {"Mekong", "Somalia"}
        assert config.patch_size == 256


class TestLoadChipPathConfig:
    def test_reads_the_chip_path_back_from_the_stored_config_json(self):
        assert load_chip_path_config(CONFIG.canonical_json()) == CONFIG.chip_path


class TestReleasedLabelStreamChips:
    RELEASED = replace(
        CONFIG, splits=replace(CONFIG.splits, released_label_stream_chips=frozenset({"Mekong_1"}))
    )

    def test_a_config_without_released_chips_keeps_its_canonical_json(self):
        assert "released_label_stream_chips" not in CONFIG.canonical_json()

    def test_released_chips_change_the_id(self):
        assert dataset_version_id(MANIFEST, self.RELEASED) != dataset_version_id(MANIFEST, CONFIG)

    def test_config_reads_back_from_the_stored_config_json(self):
        for config in (CONFIG, self.RELEASED):
            assert dataset_config_from_json(config.canonical_json()) == config
