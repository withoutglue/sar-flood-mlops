"""Label batches: the Label stream released one batch of Chips at a time.

The plan is fixed: the Label stream Chips of one named Dataset version, shuffled with a seed
and cut into batches of a fixed size, so batch N always holds the same Chips. Each Chip comes
once, mixed across the Label stream Events. Batches are released in order, each once; a
`label_batches` row records the release and the Chips it gave.

The Champion of the moment is scored on each released batch once, on the Patches of its own
Dataset version, and compared with its pooled val IoU (ADR 0001: on the Water mask).
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from sarflood.data.patch_tables import AppendOnlyTable
from sarflood.evaluate import ChipScore, ConfusionCounts
from sarflood.infer import ChampionLineage

LabelBatch = tuple[str, ...]  # chip IDs


@dataclass(frozen=True)
class LabelStreamConfig:
    dataset_version_name: str  # whose Label stream Chips are planned, e.g. v1
    batch_size: int  # Chips per Label batch; the last batch may be smaller
    seed: int

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")


def load_label_stream_config(path: Path) -> LabelStreamConfig:
    raw = yaml.safe_load(path.read_text())
    return LabelStreamConfig(
        dataset_version_name=str(raw["dataset_version_name"]),
        batch_size=int(raw["batch_size"]),
        seed=int(raw["seed"]),
    )


def plan_label_batches(chip_ids: list[str], config: LabelStreamConfig) -> list[LabelBatch]:
    """Label batch 1, 2, ... as list items 0, 1, ...; the same for the same Chips and config."""
    if not chip_ids:
        raise ValueError("no Label stream Chips to plan")
    chips = sorted(set(chip_ids))
    order = np.random.default_rng(config.seed).permutation(len(chips))
    shuffled = [chips[index] for index in order]
    size = config.batch_size
    return [tuple(shuffled[start : start + size]) for start in range(0, len(shuffled), size)]


@dataclass(frozen=True)
class LabelStreamPlan:
    dataset_version: str  # ID of the Dataset version whose Label stream Chips were planned
    config: LabelStreamConfig
    batches: list[LabelBatch]  # batch N at index N - 1


@dataclass(frozen=True)
class LabelBatchRecord:
    """One released Label batch and the plan it came from."""

    batch_number: int
    chip_ids: list[str]
    plan_dataset_version: str
    batch_size: int
    seed: int
    n_batches: int  # in the plan
    released_at: datetime


LABEL_BATCHES = AppendOnlyTable(
    name="label_batches",
    row_type=LabelBatchRecord,
    comment="One row per released Label batch: its Chips and the plan they came from",
    checks={
        "batch_in_plan": "batch_number BETWEEN 1 AND n_batches",
        "batch_has_chips": "size(chip_ids) > 0",
    },
)


def release_label_batch(
    plan: LabelStreamPlan, released: list[LabelBatchRecord], batch_number: int, now: datetime
) -> LabelBatchRecord:
    """The `label_batches` row for releasing batch N. Refuses a batch outside the plan, one
    already released, one whose predecessor is not released yet, and a plan other than the
    one earlier batches came from."""
    n_batches = len(plan.batches)
    if not 1 <= batch_number <= n_batches:
        raise ValueError(f"no Label batch {batch_number}: the plan has batches 1 to {n_batches}")
    numbers = {batch.batch_number for batch in released}
    if batch_number in numbers:
        raise ValueError(f"Label batch {batch_number} is already released")
    if batch_number > 1 and batch_number - 1 not in numbers:
        raise ValueError(f"Label batch {batch_number}: release batch {batch_number - 1} first")
    for batch in released:
        planned = plan.batches[batch.batch_number - 1] if batch.batch_number <= n_batches else ()
        if list(planned) != batch.chip_ids:
            raise ValueError(f"the plan differs from released batch {batch.batch_number}")
    return LabelBatchRecord(
        batch_number=batch_number,
        chip_ids=list(plan.batches[batch_number - 1]),
        plan_dataset_version=plan.dataset_version,
        batch_size=plan.config.batch_size,
        seed=plan.config.seed,
        n_batches=n_batches,
        released_at=now,
    )


@dataclass(frozen=True)
class LabelBatchPerformanceRecord:
    """The Champion's pooled IoU on one released Label batch, against its val IoU."""

    batch_number: int
    model_name: str
    model_version: str
    dataset_version: str  # the Champion's; the Patch windows scored come from it
    n_chips: int  # in the batch
    n_chips_scored: int  # with at least one Patch in the Champion's Dataset version
    iou: float  # pooled over the scored Chips; NaN if no water in label or prediction
    precision: float
    recall: float
    champion_val_iou: float
    iou_drop: float  # champion_val_iou - iou
    iou_drop_threshold: float
    performance_drop_warn: bool
    measured_at: datetime


LABEL_BATCH_PERFORMANCE = AppendOnlyTable(
    name="label_batch_performance",
    row_type=LabelBatchPerformanceRecord,
    comment="One row per released Label batch: pooled IoU of the Champion and its drop vs val",
    checks={"scored_chips_in_batch": "n_chips_scored BETWEEN 1 AND n_chips"},
)


def batch_performance_record(
    batch: LabelBatchRecord,
    champion: ChampionLineage,
    scores: list[ChipScore],
    champion_val_iou: float,
    iou_drop_threshold: float,
    now: datetime,
) -> LabelBatchPerformanceRecord:
    """The `label_batch_performance` row for the Champion's per-Chip scores on one batch.
    Warns when the pooled IoU is more than `iou_drop_threshold` below the val IoU. A batch with
    no water in label or prediction has IoU NaN and never warns."""
    if not scores:
        raise ValueError(f"Label batch {batch.batch_number}: no scored Chip")
    stray = sorted({score.chip_id for score in scores} - set(batch.chip_ids))
    if stray:
        raise ValueError(f"Chips not in Label batch {batch.batch_number}: {stray}")
    pooled = sum((score.counts for score in scores), ConfusionCounts(0, 0, 0, 0))
    iou_drop = champion_val_iou - pooled.iou
    return LabelBatchPerformanceRecord(
        batch_number=batch.batch_number,
        model_name=champion.model_name,
        model_version=champion.model_version,
        dataset_version=champion.dataset_version,
        n_chips=len(batch.chip_ids),
        n_chips_scored=len({score.chip_id for score in scores}),
        iou=pooled.iou,
        precision=pooled.precision,
        recall=pooled.recall,
        champion_val_iou=champion_val_iou,
        iou_drop=iou_drop,
        iou_drop_threshold=iou_drop_threshold,
        performance_drop_warn=bool(iou_drop > iou_drop_threshold),
        measured_at=now,
    )
