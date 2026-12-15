"""A Dataset version as a folder: `manifests/<name>.json` beside the Patch files.

The manifest lists every Patch with paths relative to the patches root, so the same reader
works on the Volume (`/Volumes/<catalog>/<schema>/patches`), on a laptop copy and on Roihu.
Training needs no Spark and no SQL warehouse. Written once per Dataset version from the
append-only tables; a manifest is never changed.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from sarflood.data.dataset_version import load_chip_path_config
from sarflood.data.splits import PatchSplit
from sarflood.preprocess.chips import CHANNELS, ChipPathConfig

MANIFESTS_DIR = "manifests"


class VersionRow(Protocol):
    name: str
    dataset_version: str
    config_json: str


class PatchRow(Protocol):
    patch_id: str
    chip_id: str
    split: str
    row_off: int
    col_off: int
    s1_path: str
    label_path: str


@dataclass(frozen=True)
class ManifestPatch:
    patch_id: str
    chip_id: str
    split: str
    row_off: int
    col_off: int
    s1_file: str  # relative to the patches root
    label_file: str


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    dataset_version: str
    config_json: str
    patches: tuple[ManifestPatch, ...]

    @classmethod
    def from_rows(cls, root: Path, version: VersionRow, rows: list[PatchRow]) -> "DatasetManifest":
        """From a `dataset_versions` row and its `patches` rows, whose paths lie under root."""
        patches = tuple(
            ManifestPatch(
                patch_id=row.patch_id,
                chip_id=row.chip_id,
                split=row.split,
                row_off=row.row_off,
                col_off=row.col_off,
                s1_file=_relative(row.s1_path, root),
                label_file=_relative(row.label_path, root),
            )
            for row in sorted(rows, key=lambda row: row.patch_id)
        )
        return cls(version.name, version.dataset_version, version.config_json, patches)

    def to_dict(self) -> dict:
        return asdict(self)

    def write(self, root: Path) -> Path:
        """Write once. Rewriting the same content is allowed; changing it is refused."""
        path = manifest_path(root, self.name)
        text = json.dumps(self.to_dict(), indent=1, sort_keys=True)
        if path.exists() and path.read_text() != text:
            raise FileExistsError(f"{path} exists with other content; Dataset version {self.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path


class DatasetFolder:
    """Reads one Dataset version's Patches from a patches root."""

    def __init__(self, root: Path, manifest: DatasetManifest) -> None:
        self.root = root
        self.manifest = manifest

    @classmethod
    def open(cls, root: Path, name: str) -> "DatasetFolder":
        path = manifest_path(root, name)
        if not path.exists():
            raise FileNotFoundError(f"no manifest for Dataset version {name!r} at {path}")
        raw = json.loads(path.read_text())
        patches = tuple(ManifestPatch(**patch) for patch in raw.pop("patches"))
        return cls(root, DatasetManifest(**raw, patches=patches))

    @property
    def chip_path(self) -> ChipPathConfig:
        return load_chip_path_config(self.manifest.config_json)

    @property
    def released_label_stream_chips(self) -> frozenset[str]:
        """The Label stream Chips retraining moved into train; none before retraining."""
        splits = json.loads(self.manifest.config_json).get("splits", {})
        return frozenset(splits.get("released_label_stream_chips", []))

    @property
    def patch_size(self) -> int:
        """Side length of the Patches, from the first one: a Dataset version has one size."""
        image, _ = self.load(self.manifest.patches[0])
        return image.shape[-1]

    def patches(self, *splits: PatchSplit) -> list[ManifestPatch]:
        return [patch for patch in self.manifest.patches if patch.split in splits]

    def load(self, patch: ManifestPatch) -> tuple[np.ndarray, np.ndarray]:
        """(2, size, size) float32 Chip-path image and (size, size) int16 label, -1 = ignore."""
        image = np.load(self.root / patch.s1_file)
        if image.shape[0] != len(CHANNELS):
            raise ValueError(f"{patch.patch_id}: expected {len(CHANNELS)} channels, {image.shape}")
        return image, np.load(self.root / patch.label_file)


def manifest_path(root: Path, name: str) -> Path:
    return root / MANIFESTS_DIR / f"{name}.json"


def _relative(path: str, root: Path) -> str:
    return Path(path).relative_to(root).as_posix()
