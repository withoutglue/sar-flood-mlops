"""Retrain requests: which monitoring rows make the threshold check write one, and why."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sarflood.data.dataset_version import load_dataset_config
from sarflood.infer import ChampionLineage
from sarflood.label_stream import LabelBatchPerformanceRecord, LabelBatchRecord
from sarflood.monitor import DriftWindowRecord
from sarflood.retraining import (
    RETRAIN_REQUESTS,
    MonitoringState,
    RetrainingPlan,
    RetrainRequestRecord,
    closed_requests,
    load_retrain_thresholds,
    plan_retraining,
    retrain_dataset_config,
    retrain_request,
    warm_start_version,
)

NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)
INTERVAL = timedelta(days=30)
CHAMPION = ChampionLineage("c.s.water_mask", "1", "abc123")


def scored_batch(batch_number: int, warn: bool = False) -> LabelBatchPerformanceRecord:
    iou = 0.4 if warn else 0.58
    return LabelBatchPerformanceRecord(
        batch_number=batch_number,
        model_name=CHAMPION.model_name,
        model_version=CHAMPION.model_version,
        dataset_version=CHAMPION.dataset_version,
        n_chips=11,
        n_chips_scored=11,
        iou=iou,
        precision=0.7,
        recall=0.7,
        champion_val_iou=0.6,
        iou_drop=0.6 - iou,
        iou_drop_threshold=0.05,
        performance_drop_warn=warn,
        measured_at=NOW - timedelta(hours=1),
    )


def drift_window(warn: bool, measured_at: datetime = NOW - timedelta(hours=2)):
    return DriftWindowRecord(
        model_name=CHAMPION.model_name,
        model_version=CHAMPION.model_version,
        dataset_version=CHAMPION.dataset_version,
        window_size=5,
        scene_ids=[f"scene{i}" for i in range(5)],
        processing_chain_versions=["sen1floods11"],
        first_predicted_at=measured_at - timedelta(hours=1),
        last_predicted_at=measured_at - timedelta(minutes=5),
        psi_vv=1.2 if warn else 0.1,
        psi_vh=1.1 if warn else 0.1,
        psi_warn_threshold=0.722,
        input_drift_warn=warn,
        measured_at=measured_at,
    )


def previous_request(
    label_batches: list[int],
    requested_at: datetime = NOW - timedelta(days=1),
    drift_window_measured_at: datetime | None = None,
) -> RetrainRequestRecord:
    return RetrainRequestRecord(
        request_id="earlier",
        requested_at=requested_at,
        reasons=["new_label_batch"],
        label_batches=label_batches,
        new_label_batches=label_batches[-1:],
        drift_window_measured_at=drift_window_measured_at,
        model_name=CHAMPION.model_name,
        champion_version=CHAMPION.model_version,
        status="open",
    )


def check(scored=(), window=None, requests=()) -> RetrainRequestRecord | None:
    state = MonitoringState(
        champion=CHAMPION,
        batch_performance=list(scored),
        latest_drift_window=window,
        requests=list(requests),
    )
    return retrain_request(state, INTERVAL, NOW, request_id="new")


class TestNoRequest:
    def test_nothing_new_within_the_interval(self):
        assert check(scored=[scored_batch(1)], requests=[previous_request([1])]) is None

    def test_a_drift_window_under_the_threshold(self):
        assert check(window=drift_window(warn=False), requests=[previous_request([])]) is None

    def test_a_drop_on_a_batch_an_earlier_request_covered(self):
        requests = [previous_request([1])]
        assert check(scored=[scored_batch(1, warn=True)], requests=requests) is None

    def test_a_warning_drift_window_an_earlier_request_covered(self):
        window = drift_window(warn=True)
        requests = [previous_request([], drift_window_measured_at=window.measured_at)]
        assert check(window=window, requests=requests) is None


class TestReasons:
    def test_a_newly_scored_batch(self):
        request = check(scored=[scored_batch(1), scored_batch(2)], requests=[previous_request([1])])
        assert request.reasons == ["new_label_batch"]
        assert request.new_label_batches == [2]

    def test_an_iou_drop_on_a_new_batch(self):
        request = check(scored=[scored_batch(1, warn=True)], requests=[previous_request([])])
        assert request.reasons == ["performance_drop", "new_label_batch"]

    def test_a_warning_drift_window_not_requested_yet(self):
        window = drift_window(warn=True)
        request = check(window=window, requests=[previous_request([])])
        assert request.reasons == ["drift_breach"]
        assert request.drift_window_measured_at == window.measured_at

    def test_the_interval_since_the_last_request_has_passed(self):
        stale = previous_request([1], requested_at=NOW - INTERVAL)
        request = check(scored=[scored_batch(1)], requests=[stale])
        assert request.reasons == ["monthly"]

    def test_no_request_ever_counts_as_due(self):
        assert check().reasons == ["monthly"]

    def test_every_reason_that_holds_is_recorded(self):
        stale = previous_request([], requested_at=NOW - 2 * INTERVAL)
        request = check(
            scored=[scored_batch(1, warn=True)], window=drift_window(warn=True), requests=[stale]
        )
        assert request.reasons == ["performance_drop", "drift_breach", "new_label_batch", "monthly"]


class TestRequestRow:
    def test_lists_every_scored_batch_and_the_new_ones_apart(self):
        request = check(
            scored=[scored_batch(2), scored_batch(1), scored_batch(3)],
            requests=[previous_request([1])],
        )
        assert request.label_batches == [1, 2, 3]
        assert request.new_label_batches == [2, 3]

    def test_is_open_for_the_current_champion(self):
        request = check()
        assert (request.request_id, request.requested_at, request.status) == ("new", NOW, "open")
        assert (request.model_name, request.champion_version) == ("c.s.water_mask", "1")
        assert request.result_model_version is None and request.closed_at is None

    def test_has_no_drift_window_when_drift_is_not_a_reason(self):
        assert check(window=drift_window(warn=False)).drift_window_measured_at is None


class TestRetrainRequestsTable:
    def test_is_not_append_only_so_the_retraining_job_can_close_requests(self):
        sql = RETRAIN_REQUESTS.create_sql("c.s.retrain_requests")
        assert "CREATE TABLE IF NOT EXISTS c.s.retrain_requests" in sql
        assert "appendOnly" not in sql

    def test_status_is_open_or_done(self):
        assert "status IN ('open', 'done')" in RETRAIN_REQUESTS.checks.values()


def request(request_id: str, label_batches: list[int], status: str = "open"):
    return replace(previous_request(label_batches), request_id=request_id, status=status)


def released(batch_number: int, chip_ids: list[str]) -> LabelBatchRecord:
    return LabelBatchRecord(
        batch_number=batch_number,
        chip_ids=chip_ids,
        plan_dataset_version="v1-id",
        batch_size=2,
        seed=14,
        n_batches=4,
        released_at=NOW - timedelta(days=2),
    )


BATCHES = [released(1, ["Mekong_1", "Somalia_1"]), released(2, ["Mekong_2", "Somalia_2"])]


class TestPlanRetraining:
    def test_nothing_to_do_without_an_open_request(self):
        assert plan_retraining([request("a", [1], status="done")], BATCHES) is None

    def test_covers_every_open_request(self):
        requests = [request("a", [1]), request("b", [1, 2]), request("c", [1], status="done")]
        assert plan_retraining(requests, BATCHES).request_ids == ["a", "b"]

    def test_trains_on_the_chips_of_every_requested_batch(self):
        plan = plan_retraining([request("a", [1]), request("b", [1, 2])], BATCHES)
        assert plan.label_batches == [1, 2]
        assert plan.chip_ids == frozenset({"Mekong_1", "Somalia_1", "Mekong_2", "Somalia_2"})

    def test_leaves_out_batches_no_open_request_names(self):
        plan = plan_retraining([request("a", [1])], BATCHES)
        assert plan.chip_ids == frozenset({"Mekong_1", "Somalia_1"})

    def test_refuses_a_requested_batch_that_was_never_released(self):
        with pytest.raises(ValueError, match=r"Label batch\(es\): \[3\]"):
            plan_retraining([request("a", [1, 3])], BATCHES)


class TestWarmStartVersion:
    def test_a_unet_champion_starts_from_its_own_weights(self):
        assert warm_start_version("5", "unet", pinned_version="3") == "5"

    def test_a_champion_without_weights_starts_from_the_pinned_unet(self):
        assert warm_start_version("1", "otsu_vh", pinned_version="3") == "3"


class TestClosedRequests:
    REQUESTS = [request("a", [1]), request("b", [1, 2]), request("c", [1, 2])]

    def close(self, requests, ids):
        return closed_requests(requests, ids, "5", "not_promoted", NOW)

    def test_only_the_named_requests_are_closed(self):
        assert [r.request_id for r in self.close(self.REQUESTS, ["a", "b"])] == ["a", "b"]

    def test_records_the_model_version_and_gate_decision(self):
        (closed,) = self.close(self.REQUESTS, ["a"])
        assert (closed.status, closed.result_model_version, closed.gate_decision) == (
            "done",
            "5",
            "not_promoted",
        )
        assert closed.closed_at == NOW

    def test_a_rerun_with_the_same_result_closes_nothing_again(self):
        done = self.close(self.REQUESTS, ["a"])
        assert self.close(done + self.REQUESTS[1:], ["a"]) == []

    def test_refuses_a_request_closed_with_another_result(self):
        done = closed_requests(self.REQUESTS[:1], ["a"], "4", "promoted", NOW)
        with pytest.raises(ValueError, match="a"):
            self.close(done, ["a"])

    def test_refuses_an_unknown_request(self):
        with pytest.raises(ValueError, match="zzz"):
            self.close(self.REQUESTS, ["zzz"])


def test_repo_monitoring_config_pins_the_warm_start_unet():
    path = Path(__file__).parents[1] / "configs" / "monitoring.yaml"
    assert load_retrain_thresholds(path).pinned_warm_start_version == "3"


class TestRetrainDatasetConfig:
    BASE = load_dataset_config(Path(__file__).parents[1] / "configs" / "dataset.yaml")
    PLAN = RetrainingPlan(request_ids=["a"], label_batches=[2], chip_ids=frozenset({"Mekong_2"}))

    def test_moves_the_planned_chips_into_train(self):
        config = retrain_dataset_config(self.BASE, self.PLAN)
        assert config.splits.released_label_stream_chips == {"Mekong_2"}

    def test_keeps_chips_the_warm_start_already_trained_on(self):
        splits = replace(self.BASE.splits, released_label_stream_chips=frozenset({"Mekong_1"}))
        config = retrain_dataset_config(replace(self.BASE, splits=splits), self.PLAN)
        assert config.splits.released_label_stream_chips == {"Mekong_1", "Mekong_2"}

    def test_keeps_everything_else_of_the_base(self):
        config = retrain_dataset_config(self.BASE, self.PLAN)
        assert replace(config, splits=self.BASE.splits) == self.BASE
