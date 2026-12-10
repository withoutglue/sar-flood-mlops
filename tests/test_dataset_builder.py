from datetime import UTC, datetime

import numpy as np
import pytest

from sarflood.data.dataset_builder import DatasetBuilder, PatchFiles
from sarflood.data.dataset_version import DatasetConfig
from sarflood.data.patch_tables import DatasetVersionRecord, PatchRecord
from sarflood.data.splits import ChipRef, SplitConfig
from sarflood.preprocess.chips import ChipPathConfig, ChipRasters, Patch

CHIP_SIZE, PATCH_SIZE = 4, 2
NOW = datetime(2026, 12, 10, tzinfo=UTC)

CONFIG = DatasetConfig(
    chip_path=ChipPathConfig(vv_clip_db=(-25.0, 0.0), vh_clip_db=(-30.0, -5.0)),
    splits=SplitConfig(
        val_events=frozenset({"Spain"}),
        label_stream_events=frozenset({"Mekong"}),
        excluded_chips=frozenset({"Paraguay_1"}),
    ),
    patch_size=PATCH_SIZE,
    min_valid_fraction=0.5,
)

CHIPS = [
    ChipRef("USA_1", "USA", "train"),
    ChipRef("Spain_1", "Spain", "valid"),
    ChipRef("Mekong_1", "Mekong", "train"),
    ChipRef("USA_2", "USA", "test"),
    ChipRef("Bolivia_1", "Bolivia", "bolivia"),
    ChipRef("Paraguay_1", "Paraguay", "test"),
]


def mostly_empty_chip() -> ChipRasters:
    """Top-left Patch fully labelled; the other three Patches are 3/4 unlabelled."""
    label = np.full((CHIP_SIZE, CHIP_SIZE), -1, dtype=np.int16)
    label[:2, :2] = 1
    label[0, 2] = label[2, 0] = label[2, 2] = 0
    return ChipRasters(
        s1_db=np.full((2, CHIP_SIZE, CHIP_SIZE), -10.0, dtype=np.float32),
        label=label,
        permanent_water=np.zeros((CHIP_SIZE, CHIP_SIZE), dtype=np.uint8),
    )


class FakeStore:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.files: dict[str, Patch] = {}
        self.patch_rows: list[PatchRecord] = []
        self.version_rows: list[DatasetVersionRecord] = []

    def has_version(self, version_id: str) -> bool:
        return any(row.dataset_version == version_id for row in self.version_rows)

    def count_versions(self) -> int:
        return len(self.version_rows)

    def write_patch_files(self, version_id: str, patch_id: str, patch: Patch) -> PatchFiles:
        self.calls.append("file")
        self.files[patch_id] = patch
        return PatchFiles(
            f"/p/{version_id}/{patch_id}_s1.tif", f"/p/{version_id}/{patch_id}_label.tif"
        )

    def has_patch_rows(self, version_id: str) -> bool:
        return any(row.dataset_version == version_id for row in self.patch_rows)

    def append_patch_rows(self, rows: list[PatchRecord]) -> None:
        self.calls.append("patch_rows")
        self.patch_rows.extend(rows)

    def append_version_row(self, row: DatasetVersionRecord) -> None:
        self.calls.append("version_row")
        self.version_rows.append(row)


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


def builder(store: FakeStore, config: DatasetConfig = CONFIG) -> DatasetBuilder:
    return DatasetBuilder(
        read_chip=lambda chip_id: mostly_empty_chip(), store=store, config=config, clock=lambda: NOW
    )


def written_patch_ids(store: FakeStore) -> set[str]:
    return {row.patch_id for row in store.patch_rows}


class TestMeasure:
    def test_summarizes_every_patch_of_every_chip_that_is_not_excluded(self, store):
        summaries = builder(store).measure(CHIPS)
        assert len(summaries) == 5 * 4
        assert {s.chip_id for s in summaries} == {c.chip_id for c in CHIPS} - {"Paraguay_1"}

    def test_writes_nothing(self, store):
        builder(store).measure(CHIPS)
        assert store.calls == []


class TestWriteOrder:
    def test_writes_files_then_patch_rows_then_the_version_row_last(self, store):
        builder(store).write(CHIPS, chips_table_version=3)
        assert store.calls[-2:] == ["patch_rows", "version_row"]
        assert set(store.calls[:-2]) == {"file"}

    def test_every_patch_row_points_to_its_files(self, store):
        builder(store).write(CHIPS, chips_table_version=3)
        row = next(r for r in store.patch_rows if r.patch_id == "USA_1_r0_c0")
        assert row.s1_path.endswith("USA_1_r0_c0_s1.tif")
        assert store.files.keys() == written_patch_ids(store)


class TestMinValidFraction:
    def test_drops_low_valid_patches_from_training_splits(self, store):
        builder(store).write(CHIPS, chips_table_version=3)
        for chip_id in ("USA_1", "Spain_1", "Mekong_1"):
            assert {p for p in written_patch_ids(store) if p.startswith(chip_id)} == {
                f"{chip_id}_r0_c0"
            }

    def test_keeps_every_patch_of_the_test_split_and_bolivia_set(self, store):
        builder(store).write(CHIPS, chips_table_version=3)
        for chip_id in ("USA_2", "Bolivia_1"):
            assert len([p for p in written_patch_ids(store) if p.startswith(chip_id)]) == 4

    def test_refuses_to_write_before_the_threshold_is_chosen(self, store):
        unset = DatasetConfig(CONFIG.chip_path, CONFIG.splits, PATCH_SIZE, None)
        with pytest.raises(ValueError, match="min_valid_fraction"):
            builder(store, unset).write(CHIPS, chips_table_version=3)


class TestVersionRow:
    def test_records_the_split_choices_threshold_and_counts(self, store):
        result = builder(store).write(CHIPS, chips_table_version=3)
        (row,) = store.version_rows
        assert row.dataset_version == result.version_id
        assert row.name == "v1"
        assert row.n_patches == len(store.patch_rows) == 3 + 8
        assert row.min_valid_fraction == 0.5
        assert row.label_stream_events == ["Mekong"]
        assert row.val_events == ["Spain"]
        assert row.excluded_chips == ["Paraguay_1"]
        assert row.chips_table_version == 3
        assert row.created_at == NOW

    def test_reports_patch_counts_per_split(self, store):
        result = builder(store).write(CHIPS, chips_table_version=3)
        assert result.split_counts == {
            "train": 1,
            "val": 1,
            "label_stream": 1,
            "test": 4,
            "bolivia": 4,
        }

    def test_patch_rows_carry_event_split_and_version(self, store):
        result = builder(store).write(CHIPS, chips_table_version=3)
        row = next(r for r in store.patch_rows if r.patch_id == "Mekong_1_r0_c0")
        assert (row.event, row.split, row.dataset_version) == (
            "Mekong",
            "label_stream",
            result.version_id,
        )
        assert (row.valid_fraction, row.water_fraction) == (1.0, 1.0)


class TestRerun:
    def test_same_input_writes_nothing_new(self, store):
        first = builder(store).write(CHIPS, chips_table_version=3)
        calls_after_first = list(store.calls)
        second = builder(store).write(CHIPS, chips_table_version=4)
        assert second.version_id == first.version_id
        assert not second.written
        assert store.calls == calls_after_first

    def test_finishes_a_run_interrupted_after_the_patch_rows(self, store):
        builder(store).write(CHIPS, chips_table_version=3)
        store.version_rows.clear()
        store.calls.clear()
        builder(store).write(CHIPS, chips_table_version=3)
        assert "patch_rows" not in store.calls
        assert store.calls[-1] == "version_row"
