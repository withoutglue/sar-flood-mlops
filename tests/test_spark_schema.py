from dataclasses import dataclass
from datetime import date, datetime

import pytest

from sarflood.spark_schema import UnsupportedFieldTypeError, column_definitions, ddl_for


@dataclass
class Row:
    name: str
    count: int
    ok: bool
    day: date
    score: float
    maybe: float | None
    tags: list[str]
    at: datetime


def test_maps_every_field_in_declaration_order():
    assert ddl_for(Row) == (
        "name STRING, count INT, ok BOOLEAN, day DATE, score DOUBLE, maybe DOUBLE, "
        "tags ARRAY<STRING>, at TIMESTAMP"
    )


def test_column_definitions_make_non_optional_fields_not_null():
    assert column_definitions(Row) == [
        "name STRING NOT NULL",
        "count INT NOT NULL",
        "ok BOOLEAN NOT NULL",
        "day DATE NOT NULL",
        "score DOUBLE NOT NULL",
        "maybe DOUBLE",
        "tags ARRAY<STRING> NOT NULL",
        "at TIMESTAMP NOT NULL",
    ]


def test_unsupported_type_names_the_field():
    @dataclass
    class Bad:
        blob: bytes

    with pytest.raises(UnsupportedFieldTypeError, match="blob"):
        ddl_for(Bad)


def test_integer_lists_are_bigint_arrays_so_pixel_counts_fit():
    @dataclass
    class Counts:
        counts: list[int]

    assert ddl_for(Counts) == "counts ARRAY<BIGINT>"


def test_float_lists_are_double_arrays():
    @dataclass
    class Metrics:
        iou: list[float]

    assert ddl_for(Metrics) == "iou ARRAY<DOUBLE>"
