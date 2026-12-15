"""Label batches: a fixed plan of Label stream Chips, released one batch at a time, and the
Champion's performance on each released batch."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from sarflood.evaluate import ChipScore, ConfusionCounts
from sarflood.infer import ChampionLineage
from sarflood.label_stream import (
    LabelBatchRecord,
    LabelStreamConfig,
    LabelStreamPlan,
    batch_performance_record,
    plan_label_batches,
    release_label_batch,
)

CHIPS = [f"Mekong_{i}" for i in range(4)] + [f"Somalia_{i}" for i in range(3)]
CONFIG = LabelStreamConfig(dataset_version_name="v1", batch_size=3, seed=7)
NOW = datetime(2026, 12, 15, tzinfo=UTC)
PLAN = LabelStreamPlan(
    dataset_version="abc123",
    config=CONFIG,
    batches=[("Mekong_2", "Somalia_0", "Mekong_0"), ("Somalia_1", "Mekong_3", "Somalia_2")],
)


class TestPlanLabelBatches:
    def test_cuts_fixed_size_batches_with_a_smaller_last_one(self):
        assert [len(batch) for batch in plan_label_batches(CHIPS, CONFIG)] == [3, 3, 1]

    def test_puts_every_chip_in_exactly_one_batch(self):
        planned = [chip for batch in plan_label_batches(CHIPS, CONFIG) for chip in batch]
        assert sorted(planned) == sorted(CHIPS)

    def test_does_not_depend_on_the_order_chips_are_read_in(self):
        assert plan_label_batches(CHIPS, CONFIG) == plan_label_batches(CHIPS[::-1], CONFIG)

    def test_mixes_events_instead_of_keeping_the_read_order(self):
        assert plan_label_batches(CHIPS, CONFIG)[0] != tuple(sorted(CHIPS)[:3])

    def test_refuses_an_empty_label_stream(self):
        with pytest.raises(ValueError, match="no Label stream Chips"):
            plan_label_batches([], CONFIG)

    def test_config_refuses_a_batch_size_below_one(self):
        with pytest.raises(ValueError, match="batch_size"):
            LabelStreamConfig(dataset_version_name="v1", batch_size=0, seed=7)


def released(*batch_numbers: int) -> list[LabelBatchRecord]:
    """Release batches of PLAN in the order given."""
    records: list[LabelBatchRecord] = []
    for number in batch_numbers:
        records.append(release_label_batch(PLAN, records, number, NOW))
    return records


class TestReleaseLabelBatch:
    def test_releases_the_planned_chips_of_the_first_batch(self):
        record = release_label_batch(PLAN, released=[], batch_number=1, now=NOW)
        assert record.batch_number == 1
        assert record.chip_ids == ["Mekong_2", "Somalia_0", "Mekong_0"]
        assert record.released_at == NOW

    def test_records_the_plan_it_came_from(self):
        record = release_label_batch(PLAN, released(1), batch_number=2, now=NOW)
        assert (record.plan_dataset_version, record.batch_size, record.seed) == ("abc123", 3, 7)
        assert record.n_batches == 2

    def test_never_releases_a_batch_twice(self):
        with pytest.raises(ValueError, match="already released"):
            release_label_batch(PLAN, released(1), batch_number=1, now=NOW)

    def test_releases_batches_in_order(self):
        with pytest.raises(ValueError, match="release batch 1 first"):
            release_label_batch(PLAN, released=[], batch_number=2, now=NOW)

    @pytest.mark.parametrize("batch_number", [0, 3])
    def test_refuses_a_batch_outside_the_plan(self, batch_number):
        with pytest.raises(ValueError, match="plan has batches 1 to 2"):
            release_label_batch(PLAN, released(1, 2), batch_number=batch_number, now=NOW)

    def test_refuses_a_plan_that_differs_from_the_released_batches(self):
        reseeded = LabelStreamPlan("abc123", replace(CONFIG, seed=8), PLAN.batches[::-1])
        with pytest.raises(ValueError, match="plan differs from released batch 1"):
            release_label_batch(reseeded, released(1), batch_number=2, now=NOW)


CHAMPION = ChampionLineage("c.s.water_mask", "1", "abc123")
BATCH_1 = release_label_batch(PLAN, released=[], batch_number=1, now=NOW)
# Pooled over both Chips: tp 10, fp 5, fn 5 -> IoU 0.5.
SCORES = [
    ChipScore("Mekong_2", "label_stream", ConfusionCounts(tp=6, fp=2, fn=2, tn=90)),
    ChipScore("Somalia_0", "label_stream", ConfusionCounts(tp=4, fp=3, fn=3, tn=90)),
]


def performance(champion_val_iou: float, scores=SCORES):
    return batch_performance_record(
        BATCH_1, CHAMPION, scores, champion_val_iou, iou_drop_threshold=0.05, now=NOW
    )


class TestBatchPerformanceRecord:
    def test_pools_the_chips_of_the_batch(self):
        record = performance(champion_val_iou=0.6)
        assert record.iou == pytest.approx(0.5)
        assert record.n_chips_scored == 2
        assert record.n_chips == 3

    def test_warns_when_iou_drops_more_than_the_threshold_below_val(self):
        record = performance(champion_val_iou=0.6)
        assert record.iou_drop == pytest.approx(0.1)
        assert record.performance_drop_warn

    def test_does_not_warn_on_a_drop_within_the_threshold(self):
        assert not performance(champion_val_iou=0.54).performance_drop_warn

    def test_does_not_warn_when_the_batch_beats_val(self):
        record = performance(champion_val_iou=0.4)
        assert record.iou_drop == pytest.approx(-0.1)
        assert not record.performance_drop_warn

    def test_carries_the_champion_lineage_and_threshold(self):
        record = performance(champion_val_iou=0.6)
        assert (record.batch_number, record.model_version, record.dataset_version) == (
            1,
            "1",
            "abc123",
        )
        assert (record.champion_val_iou, record.iou_drop_threshold) == (0.6, 0.05)

    def test_refuses_a_score_of_a_chip_outside_the_batch(self):
        stray = ChipScore("Somalia_1", "label_stream", ConfusionCounts(1, 1, 1, 1))
        with pytest.raises(ValueError, match="not in Label batch 1"):
            performance(champion_val_iou=0.6, scores=[*SCORES, stray])

    def test_refuses_a_batch_without_scores(self):
        with pytest.raises(ValueError, match="no scored Chip"):
            performance(champion_val_iou=0.6, scores=[])
