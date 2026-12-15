"""Append-only Delta tables that version the model-ready patch dataset.

A dataset version is written in two steps: first all of its `patches` rows, then one
`dataset_versions` row. That last row is the commit marker. Readers join `patches` to
`dataset_versions`, so rows from an interrupted run (no version row) are never used.
Append-only means an existing version can never be changed, only superseded.
"""

from dataclasses import dataclass, fields
from datetime import datetime
from typing import ClassVar

from sarflood.data.splits import PatchSplit
from sarflood.spark_schema import column_definitions


@dataclass(frozen=True)
class PatchRecord:
    """One square patch cut from a chip. Fractions are shares of the patch area."""

    patch_id: str
    dataset_version: str
    chip_id: str
    event: str
    split: str
    row_off: int
    col_off: int
    patch_size: int
    s1_path: str
    label_path: str
    valid_fraction: float
    water_fraction: float
    permanent_water_fraction: float


@dataclass(frozen=True)
class DatasetVersionRecord:
    """The commit marker of a Dataset version, with the choices that define it."""

    dataset_version: str  # sha256 of the sorted Patch manifest plus config_json
    name: str  # v1, v2, ... in commit order; for people, not for joins
    n_patches: int
    patch_size: int
    stride: int
    min_valid_fraction: float
    val_events: list[str]
    label_stream_events: list[str]
    excluded_chips: list[str]
    config_json: str
    chips_table_version: int
    created_at: datetime


@dataclass(frozen=True)
class TableSpec:
    """A Delta table whose columns come from a row dataclass. Rows may be updated."""

    name: str
    row_type: type
    comment: str
    checks: dict[str, str]  # constraint name -> SQL boolean expression
    properties: ClassVar[str] = ""

    def statements(self, full_name: str) -> list[str]:
        return [self.create_sql(full_name), *self.constraint_statements(full_name)]

    def create_sql(self, full_name: str) -> str:
        columns = ",\n    ".join(column_definitions(self.row_type))
        return (
            f"CREATE TABLE IF NOT EXISTS {full_name} (\n    {columns}\n)\n"
            f"COMMENT '{self.comment}'{self.properties}"
        )

    def constraint_statements(self, full_name: str) -> list[str]:
        return [
            statement
            for name, expression in self.checks.items()
            for statement in (
                f"ALTER TABLE {full_name} DROP CONSTRAINT IF EXISTS {name}",
                f"ALTER TABLE {full_name} ADD CONSTRAINT {name} CHECK ({expression})",
            )
        ]


class AppendOnlyTable(TableSpec):
    """A Delta table that refuses updates and deletes."""

    properties: ClassVar[str] = "\nTBLPROPERTIES ('delta.appendOnly' = 'true')"


def _unit_interval_checks(row_type: type) -> dict[str, str]:
    return {
        f"{field.name}_in_unit_interval": f"{field.name} BETWEEN 0 AND 1"
        for field in fields(row_type)
        if field.name.endswith("_fraction")
    }


def _known_split_check() -> str:
    return "split IN (" + ", ".join(f"'{split}'" for split in PatchSplit) + ")"


PATCHES = AppendOnlyTable(
    name="patches",
    row_type=PatchRecord,
    comment="Model-ready patches per dataset_version; join dataset_versions before use",
    checks={
        **_unit_interval_checks(PatchRecord),
        "known_split": _known_split_check(),
        "positive_patch_size": "patch_size > 0",
        "non_negative_offsets": "row_off >= 0 AND col_off >= 0",
    },
)

DATASET_VERSIONS = AppendOnlyTable(
    name="dataset_versions",
    row_type=DatasetVersionRecord,
    comment="One row per committed patch dataset version, with its manifest hash and params",
    checks={
        **_unit_interval_checks(DatasetVersionRecord),
        "positive_patch_size": "patch_size > 0",
        "positive_stride": "stride > 0",
        "non_negative_n_patches": "n_patches >= 0",
    },
)

APPEND_ONLY_TABLES = (PATCHES, DATASET_VERSIONS)
