"""Spark DDL schemas derived from row dataclasses, so the two cannot drift apart.

`Optional` fields (`X | None`) are nullable columns; every other field is NOT NULL.
"""

from dataclasses import Field, fields
from datetime import date, datetime
from types import NoneType, UnionType
from typing import get_args

SPARK_TYPES = {
    str: "STRING",
    int: "INT",
    bool: "BOOLEAN",
    date: "DATE",
    datetime: "TIMESTAMP",
    float: "DOUBLE",
    list[str]: "ARRAY<STRING>",
    list[int]: "ARRAY<BIGINT>",
    list[float]: "ARRAY<DOUBLE>",
}


class UnsupportedFieldTypeError(TypeError):
    """A dataclass field has a type with no Spark mapping in SPARK_TYPES."""


def ddl_for(row_type: type) -> str:
    """Schema string for `createDataFrame`; nullability is left to Spark."""
    return ", ".join(f"{field.name} {_spark_type(field)}" for field in fields(row_type))


def column_definitions(row_type: type) -> list[str]:
    """Column definitions for `CREATE TABLE`, with NOT NULL on every non-optional field."""
    return [_column_definition(field) for field in fields(row_type)]


def _column_definition(field: Field) -> str:
    definition = f"{field.name} {_spark_type(field)}"
    return definition if _is_optional(field) else f"{definition} NOT NULL"


def _spark_type(field: Field) -> str:
    try:
        return SPARK_TYPES[_without_none(field.type)]
    except KeyError:
        raise UnsupportedFieldTypeError(f"{field.name}: no Spark type for {field.type}") from None


def _is_optional(field: Field) -> bool:
    return isinstance(field.type, UnionType) and NoneType in get_args(field.type)


def _without_none(annotation):
    if not isinstance(annotation, UnionType):
        return annotation
    (base,) = (arg for arg in get_args(annotation) if arg is not NoneType)
    return base
