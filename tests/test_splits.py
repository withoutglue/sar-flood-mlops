from dataclasses import replace

import pytest

from sarflood.data.splits import (
    ChipRef,
    PatchSplit,
    SplitConfig,
    SplitConfigError,
    assign_splits,
)

CONFIG = SplitConfig(
    val_events=frozenset({"Spain"}),
    label_stream_events=frozenset({"Mekong", "Somalia"}),
    excluded_chips=frozenset({"Paraguay_34417"}),
)

CHIPS = [
    ChipRef("USA_1", "USA", "train"),
    ChipRef("USA_2", "USA", "valid"),
    ChipRef("USA_3", "USA", "test"),
    ChipRef("Spain_1", "Spain", "train"),
    ChipRef("Spain_2", "Spain", "valid"),
    ChipRef("Mekong_1", "Mekong", "train"),
    ChipRef("Mekong_2", "Mekong", "test"),
    ChipRef("Somalia_1", "Somalia", "valid"),
    ChipRef("Bolivia_1", "Bolivia", "bolivia"),
    ChipRef("Paraguay_34417", "Paraguay", "test"),
]


def splits() -> dict[str, PatchSplit]:
    return assign_splits(CHIPS, CONFIG)


class TestTrainVal:
    def test_official_train_and_valid_chips_of_a_val_event_go_to_val(self):
        assert splits()["Spain_1"] == splits()["Spain_2"] == PatchSplit.VAL

    def test_official_train_and_valid_chips_of_other_events_go_to_train(self):
        assert splits()["USA_1"] == splits()["USA_2"] == PatchSplit.TRAIN

    def test_no_event_is_in_both_train_and_val(self):
        events = {chip.chip_id: chip.event for chip in CHIPS}
        by_split = {
            split: {events[c] for c, s in splits().items() if s is split}
            for split in (PatchSplit.TRAIN, PatchSplit.VAL)
        }
        assert not by_split[PatchSplit.TRAIN] & by_split[PatchSplit.VAL]


class TestHeldOutSets:
    def test_official_test_chips_stay_in_test_even_for_label_stream_events(self):
        assert splits()["USA_3"] == splits()["Mekong_2"] == PatchSplit.TEST

    def test_bolivia_set_is_taken_as_is(self):
        assert splits()["Bolivia_1"] == PatchSplit.BOLIVIA

    def test_label_stream_events_are_held_out_of_train_and_val(self):
        assert splits()["Mekong_1"] == splits()["Somalia_1"] == PatchSplit.LABEL_STREAM

    def test_excluded_chips_get_no_split(self):
        assert "Paraguay_34417" not in splits()


class TestConfigChecks:
    def test_an_event_cannot_be_both_val_and_label_stream(self):
        with pytest.raises(SplitConfigError, match="Spain"):
            SplitConfig(
                val_events=frozenset({"Spain"}),
                label_stream_events=frozenset({"Spain"}),
                excluded_chips=frozenset(),
            )

    def test_rejects_an_event_that_has_no_chips(self):
        config = SplitConfig(
            val_events=frozenset({"Sri Lanka"}),
            label_stream_events=frozenset(),
            excluded_chips=frozenset(),
        )
        with pytest.raises(SplitConfigError, match="Sri Lanka"):
            assign_splits(CHIPS, config)

    def test_rejects_an_excluded_chip_that_does_not_exist(self):
        config = SplitConfig(
            val_events=frozenset(),
            label_stream_events=frozenset(),
            excluded_chips=frozenset({"Paraguay_99999"}),
        )
        with pytest.raises(SplitConfigError, match="Paraguay_99999"):
            assign_splits(CHIPS, config)

    def test_bolivia_cannot_be_a_val_or_label_stream_event(self):
        config = SplitConfig(
            val_events=frozenset(),
            label_stream_events=frozenset({"Bolivia"}),
            excluded_chips=frozenset(),
        )
        with pytest.raises(SplitConfigError, match="Bolivia"):
            assign_splits(CHIPS, config)


class TestReleasedLabelStreamChips:
    """Retraining moves released Label batch Chips into train; the rest stay held out."""

    RELEASED = replace(CONFIG, released_label_stream_chips=frozenset({"Mekong_1"}))

    def test_released_chips_go_to_train(self):
        assert assign_splits(CHIPS, self.RELEASED)["Mekong_1"] == PatchSplit.TRAIN

    def test_unreleased_label_stream_chips_stay_held_out(self):
        assert assign_splits(CHIPS, self.RELEASED)["Somalia_1"] == PatchSplit.LABEL_STREAM

    @pytest.mark.parametrize("chip_id", ["Mekong_2", "Bolivia_1", "USA_1", "Spain_1"])
    def test_refuses_a_chip_that_is_not_a_label_stream_chip(self, chip_id):
        config = replace(CONFIG, released_label_stream_chips=frozenset({chip_id}))
        with pytest.raises(SplitConfigError, match=chip_id):
            assign_splits(CHIPS, config)

    def test_refuses_an_unknown_chip(self):
        config = replace(CONFIG, released_label_stream_chips=frozenset({"Mekong_9"}))
        with pytest.raises(SplitConfigError, match="Mekong_9"):
            assign_splits(CHIPS, config)
