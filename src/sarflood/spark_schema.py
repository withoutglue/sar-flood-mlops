"""Spark DDL schemas derived from row dataclasses, so the two cannot drift apart."""

from dataclasses import fields
from datetime import date

SPARK_TYPES = {
    str: "STRING",
    int: "INT",
    bool: "BOOLEAN",
    date: "DATE",
    float: "DOUBLE",
    float | None: "DOUBLE",
    list[str]: "ARRAY<STRING>",
}


class UnsupportedFieldTypeError(TypeError):
    """A dataclass field has a type with no Spark mapping in SPARK_TYPES."""


def ddl_for(row_type: type) -> str:
    return ", ".join(f"{field.name} {_spark_type(field)}" for field in fields(row_type))


def _spark_type(field) -> str:
    try:
        return SPARK_TYPES[field.type]
    except KeyError:
        raise UnsupportedFieldTypeError(f"{field.name}: no Spark type for {field.type}") from None
