"""Unity Catalog storage locations: the single source of truth for schema and Volume names."""

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

VOLUMES_MOUNT = Path("/Volumes")
SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class InvalidIdentifierError(ValueError):
    """A catalog, schema or table name is not a plain identifier, so it is unsafe to put in SQL."""


class Volume(StrEnum):
    RAW = "raw"
    PATCHES = "patches"
    LANDING = "landing"
    PREDICTIONS = "predictions"

    @property
    def comment(self) -> str:
        return _VOLUME_COMMENTS[self]


@dataclass(frozen=True)
class UcSchema:
    catalog: str
    name: str

    def __post_init__(self) -> None:
        _require_safe_identifier(self.catalog)
        _require_safe_identifier(self.name)

    @property
    def full_name(self) -> str:
        return f"{self.catalog}.{self.name}"

    def table_full_name(self, table: str) -> str:
        _require_safe_identifier(table)
        return f"{self.full_name}.{table}"

    def volume_full_name(self, volume: Volume) -> str:
        return f"{self.full_name}.{volume}"

    def volume_path(self, volume: Volume) -> Path:
        return VOLUMES_MOUNT / self.catalog / self.name / str(volume)


_VOLUME_COMMENTS = {
    Volume.RAW: "Source data as downloaded (Sen1Floods11, GRD Products)",
    Volume.PATCHES: "Model-ready 256x256 patches and masks",
    Volume.LANDING: "Inference input: sigma0 dB GeoTIFFs (VV, VH), EPSG:4326, 10 m",
    Volume.PREDICTIONS: "Batch inference output: Water mask GeoTIFFs per model version",
}


def _require_safe_identifier(identifier: str) -> None:
    if not SAFE_IDENTIFIER.match(identifier):
        raise InvalidIdentifierError(f"not a plain identifier: {identifier!r}")
