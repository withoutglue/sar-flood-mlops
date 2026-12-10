from pathlib import Path

import pytest

from sarflood.storage import InvalidIdentifierError, UcSchema, Volume


class TestUcSchema:
    def test_full_name_joins_catalog_and_schema(self):
        assert UcSchema("workspace", "sarflood_dev").full_name == "workspace.sarflood_dev"

    def test_volume_full_name_is_three_level(self):
        schema = UcSchema("workspace", "sarflood_dev")
        assert schema.volume_full_name(Volume.RAW) == "workspace.sarflood_dev.raw"

    def test_volume_path_is_under_volumes_mount(self):
        schema = UcSchema("workspace", "sarflood_dev")
        assert schema.volume_path(Volume.LANDING) == Path("/Volumes/workspace/sarflood_dev/landing")

    def test_table_full_name_is_three_level(self):
        schema = UcSchema("workspace", "sarflood_dev")
        assert schema.table_full_name("chips") == "workspace.sarflood_dev.chips"

    def test_table_full_name_rejects_unsafe_table(self):
        with pytest.raises(InvalidIdentifierError):
            UcSchema("workspace", "sarflood_dev").table_full_name("chips; DROP")

    @pytest.mark.parametrize(
        "catalog, schema", [("work space", "s"), ("w", "s; DROP TABLE x"), ("", "s")]
    )
    def test_rejects_unsafe_identifiers(self, catalog: str, schema: str):
        with pytest.raises(InvalidIdentifierError):
            UcSchema(catalog, schema)


class TestVolume:
    def test_every_volume_has_a_comment(self):
        assert all(volume.comment for volume in Volume)

    def test_volume_names_are_the_planned_four(self):
        assert {str(v) for v in Volume} == {"raw", "patches", "landing", "predictions"}
