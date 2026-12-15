"""Assign each Chip to the split its Patches go to.

Train and val are split by Event, so no Event has Patches in both. The Test split and the
Bolivia set are taken as Sen1Floods11 defines them. The official train and valid Chips of the
Label stream Events are held out of both train and val, until retraining moves released
Label batch Chips into train. They never go to the Bolivia set or Test split.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from sarflood.data.chip_catalog import Split


class PatchSplit(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    BOLIVIA = "bolivia"
    LABEL_STREAM = "label_stream"


class SplitConfigError(ValueError):
    """The split config names Events or Chips that do not fit the Chips it is applied to."""


@dataclass(frozen=True)
class ChipRef:
    chip_id: str
    event: str  # the `location` column of the `chips` table
    official_split: str


@dataclass(frozen=True)
class SplitConfig:
    val_events: frozenset[str]
    label_stream_events: frozenset[str]
    excluded_chips: frozenset[str]
    # Label stream Chips of released Label batches, moved into train by retraining
    released_label_stream_chips: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        both = self.val_events & self.label_stream_events
        if both:
            raise SplitConfigError(f"events both val and label stream: {sorted(both)}")

    @property
    def named_events(self) -> frozenset[str]:
        return self.val_events | self.label_stream_events


def assign_splits(chips: Iterable[ChipRef], config: SplitConfig) -> dict[str, PatchSplit]:
    """Map chip_id to split; excluded Chips are left out."""
    chips = list(chips)
    _require_config_fits(chips, config)
    return {
        chip.chip_id: _split_of(chip, config)
        for chip in chips
        if chip.chip_id not in config.excluded_chips
    }


def _split_of(chip: ChipRef, config: SplitConfig) -> PatchSplit:
    official = Split(chip.official_split)
    if official is Split.TEST:
        return PatchSplit.TEST
    if official is Split.BOLIVIA:
        return PatchSplit.BOLIVIA
    if chip.event in config.label_stream_events:
        if chip.chip_id in config.released_label_stream_chips:
            return PatchSplit.TRAIN
        return PatchSplit.LABEL_STREAM
    if chip.event in config.val_events:
        return PatchSplit.VAL
    return PatchSplit.TRAIN


def _require_config_fits(chips: list[ChipRef], config: SplitConfig) -> None:
    unknown_events = config.named_events - {chip.event for chip in chips}
    if unknown_events:
        raise SplitConfigError(f"events with no chips: {sorted(unknown_events)}")
    unknown_chips = config.excluded_chips - {chip.chip_id for chip in chips}
    if unknown_chips:
        raise SplitConfigError(f"excluded chips that do not exist: {sorted(unknown_chips)}")
    bolivia = {chip.event for chip in chips if chip.official_split == Split.BOLIVIA}
    if config.named_events & bolivia:
        raise SplitConfigError(f"the Bolivia set cannot be val or label stream: {sorted(bolivia)}")
    label_stream = {
        chip.chip_id
        for chip in chips
        if chip.event in config.label_stream_events
        and Split(chip.official_split) not in (Split.TEST, Split.BOLIVIA)
    }
    not_label_stream = config.released_label_stream_chips - label_stream
    if not_label_stream:
        raise SplitConfigError(
            f"released Chips not in the Label stream: {sorted(not_label_stream)}"
        )
