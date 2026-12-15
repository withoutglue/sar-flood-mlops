"""Dataset version identity: a hash of the sorted Patch manifest plus the config behind it.

The same Chips and the same config always give the same ID, so a rerun can tell that the
Dataset version already exists and write nothing.

The hash covers Patch identity (Chip, split, offsets), not pixel content or the `chips` table
version: Chips rebuilt with corrected rasters under the same IDs give the same ID. Accepted
for v1; hash source file checksums if Chips are ever re-ingested with changed content.
"""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from sarflood.data.splits import SplitConfig
from sarflood.preprocess.chips import ChipPathConfig


@dataclass(frozen=True, order=True)
class ManifestEntry:
    patch_id: str
    chip_id: str
    split: str
    row_off: int
    col_off: int


@dataclass(frozen=True)
class DatasetConfig:
    chip_path: ChipPathConfig
    splits: SplitConfig
    patch_size: int
    min_valid_fraction: float | None  # None until chosen from the measured distribution

    def __post_init__(self) -> None:
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.min_valid_fraction is not None and not 0 <= self.min_valid_fraction <= 1:
            raise ValueError(f"min_valid_fraction must be in [0, 1], got {self.min_valid_fraction}")

    def canonical_json(self) -> str:
        """The config as JSON with sorted keys and sets, so equal configs give equal text.

        No released Label stream Chips leaves the key out, so the IDs of Dataset versions
        written before retraining existed stay the same.
        """
        raw = asdict(self)
        if not self.splits.released_label_stream_chips:
            del raw["splits"]["released_label_stream_chips"]
        return json.dumps(raw, sort_keys=True, default=sorted)


def load_dataset_config(path: Path) -> DatasetConfig:
    return _dataset_config(yaml.safe_load(path.read_text()))


def dataset_config_from_json(config_json: str) -> DatasetConfig:
    """The config back from a `dataset_versions.config_json` value."""
    return _dataset_config(json.loads(config_json))


def _dataset_config(raw: dict) -> DatasetConfig:
    chip_path, splits = raw["chip_path"], raw["splits"]
    return DatasetConfig(
        chip_path=_chip_path_config(chip_path),
        splits=SplitConfig(
            val_events=frozenset(splits["val_events"]),
            label_stream_events=frozenset(splits["label_stream_events"]),
            excluded_chips=frozenset(splits["excluded_chips"]),
            released_label_stream_chips=frozenset(splits.get("released_label_stream_chips", [])),
        ),
        patch_size=raw["patch_size"],
        min_valid_fraction=_optional_float(raw["min_valid_fraction"]),
    )


def load_chip_path_config(config_json: str) -> ChipPathConfig:
    """The Chip path settings from a `dataset_versions.config_json` value."""
    return _chip_path_config(json.loads(config_json)["chip_path"])


def dataset_version_id(manifest: Iterable[ManifestEntry], config: DatasetConfig) -> str:
    digest = hashlib.sha256()
    for entry in sorted(manifest):
        digest.update(_manifest_line(entry).encode())
    digest.update(config.canonical_json().encode())
    return digest.hexdigest()


def _manifest_line(entry: ManifestEntry) -> str:
    return json.dumps(asdict(entry), sort_keys=True) + "\n"


def _chip_path_config(raw: dict) -> ChipPathConfig:
    return ChipPathConfig(
        vv_clip_db=_db_range(raw["vv_clip_db"]),
        vh_clip_db=_db_range(raw["vh_clip_db"]),
    )


def _db_range(values: list) -> tuple[float, float]:
    low, high = values
    return float(low), float(high)


def _optional_float(value) -> float | None:
    return None if value is None else float(value)
