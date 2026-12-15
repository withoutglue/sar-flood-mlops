"""Retrain requests: the threshold check that asks the retraining job for a new Challenger.

A request is written when the Champion's IoU on a released Label batch drops more than the
threshold below its val IoU, when the current Champion's latest Drift window warns, when a
Label batch has been released and scored since the last request, or when no request has been
written for the retrain interval (the monthly schedule). One request carries every reason
that holds, and every Label batch released and scored so far: the retraining job fine-tunes
on all of them. The retraining job closes a request by updating its status, so this one table
is not append-only.

The retraining job (`plan_retraining`) takes every open request at once: it fine-tunes on the
Chips of every Label batch they name, starting from the Champion's weights, or from a pinned
U-Net when the Champion has none (the Otsu Baseline), and closes them all with one result.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path

import yaml

from sarflood.data.dataset_version import DatasetConfig
from sarflood.data.patch_tables import TableSpec
from sarflood.infer import ChampionLineage
from sarflood.label_stream import LabelBatchPerformanceRecord, LabelBatchRecord
from sarflood.monitor import DriftWindowRecord


class RetrainReason(StrEnum):
    """In the order a request lists them."""

    PERFORMANCE_DROP = "performance_drop"
    DRIFT_BREACH = "drift_breach"
    NEW_LABEL_BATCH = "new_label_batch"
    MONTHLY = "monthly"


class RequestStatus(StrEnum):
    OPEN = "open"
    DONE = "done"


@dataclass(frozen=True)
class RetrainRequestRecord:
    """One request for retraining. The retraining job fills the last four fields."""

    request_id: str
    requested_at: datetime
    reasons: list[str]  # RetrainReason values
    label_batches: list[int]  # every Label batch released and scored so far
    new_label_batches: list[int]  # scored since the previous request
    drift_window_measured_at: datetime | None  # the warning Drift window, if it is a reason
    model_name: str
    champion_version: str
    status: str
    result_model_version: str | None = None
    gate_decision: str | None = None
    closed_at: datetime | None = None


RETRAIN_REQUESTS = TableSpec(
    name="retrain_requests",
    row_type=RetrainRequestRecord,
    comment="One row per retrain request: reasons, Label batches, status set by retraining",
    checks={
        "known_status": "status IN (" + ", ".join(f"'{s}'" for s in RequestStatus) + ")",
        "has_a_reason": "size(reasons) > 0",
    },
)


@dataclass(frozen=True)
class RetrainThresholds:
    iou_drop_threshold: float  # on a Label batch, below the Champion's val IoU
    retrain_interval: timedelta  # with no request for this long, the schedule is due
    pinned_warm_start_version: str  # the U-Net to fine-tune when the Champion has no weights


def load_retrain_thresholds(path: Path) -> RetrainThresholds:
    """The `performance` and `retraining` sections of the monitoring config."""
    raw = yaml.safe_load(path.read_text())
    return RetrainThresholds(
        iou_drop_threshold=float(raw["performance"]["iou_drop_threshold"]),
        retrain_interval=timedelta(days=int(raw["retraining"]["retrain_interval_days"])),
        pinned_warm_start_version=str(raw["retraining"]["pinned_warm_start_version"]),
    )


@dataclass(frozen=True)
class MonitoringState:
    """What the threshold check reads."""

    champion: ChampionLineage
    batch_performance: list[LabelBatchPerformanceRecord]  # one row per scored Label batch
    latest_drift_window: DriftWindowRecord | None  # the current Champion's, if any
    requests: list[RetrainRequestRecord]  # every earlier request, open or done


def retrain_request(
    state: MonitoringState, retrain_interval: timedelta, now: datetime, request_id: str
) -> RetrainRequestRecord | None:
    """The `retrain_requests` row the monitoring state calls for, or None.

    A batch, or a warning Drift window, that an earlier request already lists is not a
    reason again, so reruns of the check do not repeat requests.
    """
    scored = sorted({row.batch_number for row in state.batch_performance})
    requested = {batch for request in state.requests for batch in request.label_batches}
    new_batches = [batch for batch in scored if batch not in requested]
    window = _unrequested_drift_breach(state)
    reasons = [
        reason
        for reason, holds in (
            (RetrainReason.PERFORMANCE_DROP, _drop_on(state.batch_performance, new_batches)),
            (RetrainReason.DRIFT_BREACH, window is not None),
            (RetrainReason.NEW_LABEL_BATCH, bool(new_batches)),
            (RetrainReason.MONTHLY, _schedule_due(state.requests, retrain_interval, now)),
        )
        if holds
    ]
    if not reasons:
        return None
    return RetrainRequestRecord(
        request_id=request_id,
        requested_at=now,
        reasons=[reason.value for reason in reasons],
        label_batches=scored,
        new_label_batches=new_batches,
        drift_window_measured_at=window.measured_at if window else None,
        model_name=state.champion.model_name,
        champion_version=state.champion.model_version,
        status=RequestStatus.OPEN.value,
    )


def _drop_on(rows: list[LabelBatchPerformanceRecord], batches: list[int]) -> bool:
    return any(row.performance_drop_warn for row in rows if row.batch_number in batches)


def _unrequested_drift_breach(state: MonitoringState) -> DriftWindowRecord | None:
    window = state.latest_drift_window
    if window is None or not window.input_drift_warn:
        return None
    requested = {request.drift_window_measured_at for request in state.requests}
    return None if window.measured_at in requested else window


def _schedule_due(
    requests: list[RetrainRequestRecord], retrain_interval: timedelta, now: datetime
) -> bool:
    if not requests:
        return True
    return now - max(request.requested_at for request in requests) >= retrain_interval


UNET_MODEL_TYPE = "unet"  # the `model_type` param of a U-Net run (`TrainConfig.params`)
RETRAIN_REQUESTS_TAG = "retrain_requests"  # on a retrained version: its request IDs, comma-joined


def retrain_request_tags(request_ids: str | None) -> dict[str, str]:
    """The model version tags of a fine-tuned version: none when it answers no request (a
    one-off fine-tuning run), so `close_retrain_requests` leaves every request alone."""
    return {RETRAIN_REQUESTS_TAG: request_ids} if request_ids else {}


@dataclass(frozen=True)
class RetrainingPlan:
    request_ids: list[str]  # every open request, closed together with one result
    label_batches: list[int]  # named by any of them
    chip_ids: frozenset[str]  # of those Label batches: moved into train


def plan_retraining(
    requests: list[RetrainRequestRecord], released: list[LabelBatchRecord]
) -> RetrainingPlan | None:
    """What one retraining run covers, or None with no open request. Refuses a request
    naming a Label batch with no `label_batches` row."""
    open_requests = [r for r in requests if r.status == RequestStatus.OPEN]
    if not open_requests:
        return None
    batches = sorted({batch for request in open_requests for batch in request.label_batches})
    chips_of = {batch.batch_number: batch.chip_ids for batch in released}
    unreleased = [batch for batch in batches if batch not in chips_of]
    if unreleased:
        raise ValueError(f"retrain requests name unreleased Label batch(es): {unreleased}")
    return RetrainingPlan(
        request_ids=[request.request_id for request in open_requests],
        label_batches=batches,
        chip_ids=frozenset(chip for batch in batches for chip in chips_of[batch]),
    )


def retrain_dataset_config(base: DatasetConfig, plan: RetrainingPlan) -> DatasetConfig:
    """The warm start's Dataset version config with the planned Label batch Chips moved into
    train, besides any it already trained on. Chip path, Patch size and splits stay as they
    are, so the gate sees the same Bolivia set and Test split."""
    released = base.splits.released_label_stream_chips | plan.chip_ids
    return replace(base, splits=replace(base.splits, released_label_stream_chips=released))


def warm_start_version(champion_version: str, champion_model_type: str, pinned_version: str) -> str:
    """The registered version whose weights fine-tuning starts from: the Champion's own when it
    is a U-Net, else the pinned U-Net."""
    return champion_version if champion_model_type == UNET_MODEL_TYPE else pinned_version


def closed_requests(
    requests: list[RetrainRequestRecord],
    request_ids: list[str],
    model_version: str,
    gate_decision: str,
    now: datetime,
) -> list[RetrainRequestRecord]:
    """The named requests that are still open, closed with the retrained version and its gate
    decision. A request already closed with the same result is skipped, so a rerun closes
    nothing; one closed with another result, or an unknown ID, is refused."""
    by_id = {request.request_id: request for request in requests}
    unknown = sorted(set(request_ids) - set(by_id))
    if unknown:
        raise ValueError(f"no retrain request(s) {unknown}")
    closed = []
    for request in (by_id[request_id] for request_id in request_ids):
        if request.status == RequestStatus.OPEN:
            closed.append(
                replace(
                    request,
                    status=RequestStatus.DONE.value,
                    result_model_version=model_version,
                    gate_decision=gate_decision,
                    closed_at=now,
                )
            )
        elif (request.result_model_version, request.gate_decision) != (
            model_version,
            gate_decision,
        ):
            raise ValueError(
                f"retrain request {request.request_id} is closed with v"
                f"{request.result_model_version} ({request.gate_decision})"
            )
    return closed
