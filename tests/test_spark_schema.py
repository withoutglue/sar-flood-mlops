from dataclasses import dataclass
from datetime import date

import pytest

from sarflood.spark_schema import UnsupportedFieldTypeError, ddl_for


@dataclass
class Row:
    name: str
    count: int
    ok: bool
    day: date
    score: float
    maybe: float | None
    tags: list[str]


def test_maps_every_field_in_declaration_order():
    assert ddl_for(Row) == (
        "name STRING, count INT, ok BOOLEAN, day DATE, score DOUBLE, maybe DOUBLE, "
        "tags ARRAY<STRING>"
    )


def test_unsupported_type_names_the_field():
    @dataclass
    class Bad:
        blob: bytes

    with pytest.raises(UnsupportedFieldTypeError, match="blob"):
        ddl_for(Bad)
