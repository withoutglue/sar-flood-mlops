from dataclasses import fields

import pytest

from sarflood.data.patch_tables import (
    APPEND_ONLY_TABLES,
    DATASET_VERSIONS,
    PATCHES,
    PatchRecord,
)
from sarflood.data.splits import PatchSplit

PATCHES_TABLE = "workspace.sarflood_dev.patches"


class TestCreateSql:
    def test_never_replaces_an_existing_table(self):
        sql = PATCHES.create_sql(PATCHES_TABLE)
        assert f"CREATE TABLE IF NOT EXISTS {PATCHES_TABLE}" in sql
        assert "REPLACE" not in sql

    def test_declares_columns_from_the_record_with_not_null(self):
        sql = PATCHES.create_sql(PATCHES_TABLE)
        assert "patch_id STRING NOT NULL" in sql
        assert "dataset_version STRING NOT NULL" in sql

    @pytest.mark.parametrize("spec", APPEND_ONLY_TABLES, ids=lambda spec: spec.name)
    def test_is_append_only(self, spec):
        assert "'delta.appendOnly' = 'true'" in spec.create_sql(f"c.s.{spec.name}")


class TestConstraintStatements:
    def test_drops_then_adds_each_check_so_reruns_succeed(self):
        statements = PATCHES.constraint_statements(PATCHES_TABLE)
        name, expression = next(iter(PATCHES.checks.items()))
        assert statements[:2] == [
            f"ALTER TABLE {PATCHES_TABLE} DROP CONSTRAINT IF EXISTS {name}",
            f"ALTER TABLE {PATCHES_TABLE} ADD CONSTRAINT {name} CHECK ({expression})",
        ]
        assert len(statements) == 2 * len(PATCHES.checks)

    def test_every_fraction_column_is_bounded_to_unit_interval(self):
        fraction_columns = [f.name for f in fields(PatchRecord) if f.name.endswith("_fraction")]
        expressions = PATCHES.checks.values()
        for column in fraction_columns:
            assert f"{column} BETWEEN 0 AND 1" in expressions

    def test_split_is_limited_to_patch_splits(self):
        allowed = ", ".join(f"'{split}'" for split in PatchSplit)
        assert f"split IN ({allowed})" in PATCHES.checks.values()

    def test_dataset_versions_bound_its_parameters(self):
        expressions = DATASET_VERSIONS.checks.values()
        assert "min_valid_fraction BETWEEN 0 AND 1" in expressions
        assert "stride > 0" in expressions


class TestStatements:
    def test_creates_before_constraining(self):
        statements = PATCHES.statements(PATCHES_TABLE)
        assert statements[0] == PATCHES.create_sql(PATCHES_TABLE)
        assert statements[1:] == PATCHES.constraint_statements(PATCHES_TABLE)


def _every_table_spec():
    from sarflood.flood_extent import SCENE_FLOOD_EXTENT
    from sarflood.infer import SCENE_PREDICTIONS
    from sarflood.label_stream import LABEL_BATCH_PERFORMANCE, LABEL_BATCHES
    from sarflood.mmu_calibration import FLOOD_CALIBRATIONS
    from sarflood.monitor import DRIFT_WINDOWS, SCENE_DRIFT
    from sarflood.retraining import RETRAIN_REQUESTS

    return [
        *APPEND_ONLY_TABLES,
        SCENE_PREDICTIONS,
        SCENE_DRIFT,
        DRIFT_WINDOWS,
        SCENE_FLOOD_EXTENT,
        FLOOD_CALIBRATIONS,
        LABEL_BATCHES,
        LABEL_BATCH_PERFORMANCE,
        RETRAIN_REQUESTS,
    ]


@pytest.mark.parametrize("spec", _every_table_spec(), ids=lambda spec: spec.name)
def test_comment_has_no_quote_that_would_end_the_sql_string(spec):
    assert "'" not in spec.comment
