"""Build a Dataset version: Chips to Patches, then files, Patch rows and the version row.

Two passes keep memory small: `measure` runs the Chip path on every Chip but keeps only
the Patch fractions, and `write` reads the selected Chips again to write their Patches.

Write order is the commit protocol: Patch files, then all Patch rows in one append, then the
`dataset_versions` row last. Readers join on that row, so an interrupted run is never used,
and a rerun finishes it. When the version row already exists, nothing is written.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from sarflood.data.dataset_version import DatasetConfig, ManifestEntry, dataset_version_id
from sarflood.data.patch_tables import DatasetVersionRecord, PatchRecord
from sarflood.data.splits import ChipRef, PatchSplit, assign_splits
from sarflood.preprocess.chips import ChipRasters, Patch, cut_patches

# Splits that train or select models; low-valid Patches only add noise there. The evaluation
# splits keep every Patch so they stay comparable with published Sen1Floods11 numbers.
FILTERED_SPLITS = frozenset({PatchSplit.TRAIN, PatchSplit.VAL, PatchSplit.LABEL_STREAM})


@dataclass(frozen=True)
class PatchFiles:
    s1_path: str
    label_path: str


class DatasetStore(Protocol):
    def has_version(self, version_id: str) -> bool: ...
    def count_versions(self) -> int: ...
    def write_patch_files(self, version_id: str, patch_id: str, patch: Patch) -> PatchFiles: ...
    def has_patch_rows(self, version_id: str) -> bool: ...
    def append_patch_rows(self, rows: list[PatchRecord]) -> None: ...
    def append_version_row(self, row: DatasetVersionRecord) -> None: ...


@dataclass(frozen=True)
class PatchSummary:
    chip_id: str
    event: str
    split: PatchSplit
    row_off: int
    col_off: int
    valid_fraction: float

    @property
    def patch_id(self) -> str:
        return f"{self.chip_id}_r{self.row_off}_c{self.col_off}"

    def manifest_entry(self) -> ManifestEntry:
        return ManifestEntry(self.patch_id, self.chip_id, self.split, self.row_off, self.col_off)


@dataclass(frozen=True)
class WriteResult:
    version_id: str
    split_counts: dict[str, int]
    written: bool

    @property
    def n_patches(self) -> int:
        return sum(self.split_counts.values())


@dataclass(frozen=True)
class DatasetBuilder:
    read_chip: Callable[[str], ChipRasters]
    store: DatasetStore
    config: DatasetConfig
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def measure(self, chips: Iterable[ChipRef]) -> list[PatchSummary]:
        chips = list(chips)
        splits = assign_splits(chips, self.config.splits)
        return [
            _summary(chip, splits[chip.chip_id], patch)
            for chip in chips
            if chip.chip_id in splits
            for patch in self._cut(chip.chip_id)
        ]

    def write(self, chips: Iterable[ChipRef], chips_table_version: int) -> WriteResult:
        min_valid = self._require_min_valid_fraction()
        selected = select_patches(self.measure(chips), min_valid)
        version_id = dataset_version_id((s.manifest_entry() for s in selected), self.config)
        split_counts = dict(Counter(str(s.split) for s in selected))
        if self.store.has_version(version_id):
            return WriteResult(version_id, split_counts, written=False)
        rows = self._write_patches(version_id, selected)
        if not self.store.has_patch_rows(version_id):
            self.store.append_patch_rows(rows)
        self.store.append_version_row(self._version_row(version_id, rows, chips_table_version))
        return WriteResult(version_id, split_counts, written=True)

    def _cut(self, chip_id: str) -> list[Patch]:
        return cut_patches(self.read_chip(chip_id), self.config.chip_path, self.config.patch_size)

    def _write_patches(self, version_id: str, selected: list[PatchSummary]) -> list[PatchRecord]:
        rows = []
        for chip_id, summaries in _by_chip(selected).items():
            patches = {(p.row_off, p.col_off): p for p in self._cut(chip_id)}
            for summary in summaries:
                patch = patches[(summary.row_off, summary.col_off)]
                files = self.store.write_patch_files(version_id, summary.patch_id, patch)
                rows.append(self._patch_row(version_id, summary, patch, files))
        return rows

    def _patch_row(
        self, version_id: str, summary: PatchSummary, patch: Patch, files: PatchFiles
    ) -> PatchRecord:
        return PatchRecord(
            patch_id=summary.patch_id,
            dataset_version=version_id,
            chip_id=summary.chip_id,
            event=summary.event,
            split=str(summary.split),
            row_off=patch.row_off,
            col_off=patch.col_off,
            patch_size=self.config.patch_size,
            s1_path=files.s1_path,
            label_path=files.label_path,
            valid_fraction=patch.valid_fraction,
            water_fraction=patch.water_fraction,
            permanent_water_fraction=patch.permanent_water_fraction,
        )

    def _version_row(
        self, version_id: str, rows: list[PatchRecord], chips_table_version: int
    ) -> DatasetVersionRecord:
        splits = self.config.splits
        return DatasetVersionRecord(
            dataset_version=version_id,
            name=f"v{self.store.count_versions() + 1}",
            n_patches=len(rows),
            patch_size=self.config.patch_size,
            stride=self.config.patch_size,
            min_valid_fraction=self._require_min_valid_fraction(),
            val_events=sorted(splits.val_events),
            label_stream_events=sorted(splits.label_stream_events),
            excluded_chips=sorted(splits.excluded_chips),
            config_json=self.config.canonical_json(),
            chips_table_version=chips_table_version,
            created_at=self.clock(),
        )

    def _require_min_valid_fraction(self) -> float:
        if self.config.min_valid_fraction is None:
            raise ValueError("min_valid_fraction is not set: measure the Patches and choose it")
        return self.config.min_valid_fraction


def select_patches(summaries: list[PatchSummary], min_valid_fraction: float) -> list[PatchSummary]:
    return [
        s
        for s in summaries
        if s.split not in FILTERED_SPLITS or s.valid_fraction >= min_valid_fraction
    ]


def _summary(chip: ChipRef, split: PatchSplit, patch: Patch) -> PatchSummary:
    return PatchSummary(
        chip_id=chip.chip_id,
        event=chip.event,
        split=split,
        row_off=patch.row_off,
        col_off=patch.col_off,
        valid_fraction=patch.valid_fraction,
    )


def _by_chip(summaries: list[PatchSummary]) -> dict[str, list[PatchSummary]]:
    grouped: dict[str, list[PatchSummary]] = {}
    for summary in summaries:
        grouped.setdefault(summary.chip_id, []).append(summary)
    return grouped
