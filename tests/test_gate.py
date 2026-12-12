from pathlib import Path

import pytest

from sarflood.evaluate import ChipScore, ConfusionCounts
from sarflood.gate import (
    GateConfig,
    GateScores,
    decide_gate,
    load_gate_config,
    require_same_gated_chips,
)

REPO_CONFIG = Path(__file__).parents[1] / "configs" / "gate.yaml"

CONFIG = GateConfig(
    splits=("bolivia", "test"),
    bootstrap_resamples=1000,
    confidence=0.95,
    margin=0.0,
    seed=0,
    baseline_version="1",
)


def chips(split: str, ious: list[float]) -> list[ChipScore]:
    """One Chip per IoU: 100 predicted-or-actual water pixels, of which IoU * 100 overlap."""
    overlaps = [round(iou * 100) for iou in ious]
    return [
        ChipScore(f"{split}_{i}", split, ConfusionCounts(tp=tp, fp=0, fn=100 - tp, tn=0))
        for i, tp in enumerate(overlaps)
    ]


def both_splits(ious: list[float]) -> list[ChipScore]:
    return chips("bolivia", ious) + chips("test", ious)


SPREAD = [0.3, 0.4, 0.5, 0.6, 0.7] * 3  # 15 Chips, mean 0.5


def shifted(delta: float) -> list[float]:
    return [iou + delta for iou in SPREAD]


class TestDecideGate:
    def test_clear_win_promotes(self):
        decision = decide_gate(
            GateScores(
                challenger=both_splits(shifted(0.2)),
                champion=both_splits(SPREAD),
                baseline=both_splits(shifted(-0.2)),
            ),
            CONFIG,
        )
        assert decision.promote
        bolivia = decision.verdict("bolivia")
        assert bolivia.n_chips == 15
        assert bolivia.challenger_iou == pytest.approx(0.7)
        assert bolivia.champion_iou == pytest.approx(0.5)
        assert bolivia.baseline_iou == pytest.approx(0.3)
        assert bolivia.diff_ci_low > 0

    def test_clear_loss_does_not_promote(self):
        decision = decide_gate(
            GateScores(
                challenger=both_splits(shifted(-0.2)),
                champion=both_splits(SPREAD),
                baseline=both_splits(shifted(-0.3)),
            ),
            CONFIG,
        )
        assert not decision.promote
        assert decision.verdict("bolivia").diff_ci_high < 0

    def test_tie_does_not_promote(self):
        # Same pooled IoU, but each Chip differs: the CI straddles zero.
        decision = decide_gate(
            GateScores(
                challenger=both_splits(SPREAD[::-1]),
                champion=both_splits(SPREAD),
                baseline=both_splits(shifted(-0.2)),
            ),
            CONFIG,
        )
        assert not decision.promote
        bolivia = decision.verdict("bolivia")
        assert bolivia.diff_ci_low < 0 < bolivia.diff_ci_high
        assert not bolivia.beats_champion

    def test_beating_the_champion_but_not_the_baseline_does_not_promote(self):
        decision = decide_gate(
            GateScores(
                challenger=both_splits(shifted(0.1)),
                champion=both_splits(shifted(-0.1)),
                baseline=both_splits(shifted(0.2)),
            ),
            CONFIG,
        )
        assert not decision.promote
        bolivia = decision.verdict("bolivia")
        assert bolivia.beats_champion
        assert not bolivia.beats_baseline

    def test_every_split_must_pass(self):
        decision = decide_gate(
            GateScores(
                challenger=chips("bolivia", shifted(0.2)) + chips("test", shifted(-0.2)),
                champion=both_splits(SPREAD),
                baseline=both_splits(shifted(-0.3)),
            ),
            CONFIG,
        )
        assert decision.verdict("bolivia").passed
        assert not decision.verdict("test").passed
        assert not decision.promote

    def test_rejects_models_scored_on_different_chips(self):
        scores = both_splits(SPREAD)
        missing_first_chip = GateScores(challenger=scores, champion=scores[1:], baseline=scores)
        with pytest.raises(ValueError, match="bolivia_0"):
            decide_gate(missing_first_chip, CONFIG)

    def test_rejects_a_split_with_no_chips(self):
        with pytest.raises(ValueError, match="test"):
            decide_gate(
                GateScores(
                    challenger=chips("bolivia", SPREAD),
                    champion=chips("bolivia", SPREAD),
                    baseline=chips("bolivia", SPREAD),
                ),
                CONFIG,
            )

    def test_counts_resamples_where_iou_is_undefined(self):
        # One of two Chips has no water in label or prediction: about 1 in 4 resamples
        # draws only that Chip, where pooled IoU is undefined.
        no_water = ChipScore("bolivia_dry", "bolivia", ConfusionCounts(tp=0, fp=0, fn=0, tn=9))
        scores = chips("bolivia", [0.5]) + [no_water]
        decision = decide_gate(
            GateScores(challenger=scores, champion=scores, baseline=scores),
            GateConfig(**{**CONFIG.__dict__, "splits": ("bolivia",)}),
        )
        assert 150 < decision.verdict("bolivia").undefined_resamples < 350


CHIP_SPLITS = {"Bolivia_1": "bolivia", "India_2": "test", "Ghana_3": "train", "Spain_4": "val"}


class TestRequireSameGatedChips:
    def test_accepts_versions_that_differ_only_outside_the_gated_splits(self):
        # A new Dataset version with a released Label batch in train (ticket 15).
        retrained = {**CHIP_SPLITS, "Mekong_5": "train"}
        require_same_gated_chips(CHIP_SPLITS, retrained, CONFIG.splits)

    def test_refuses_a_gated_chip_that_the_other_version_trains_on(self):
        leaked = {**CHIP_SPLITS, "India_2": "train"}
        with pytest.raises(ValueError, match="India_2"):
            require_same_gated_chips(CHIP_SPLITS, leaked, CONFIG.splits)

    def test_refuses_a_chip_that_moved_between_gated_splits(self):
        moved = {**CHIP_SPLITS, "Bolivia_1": "test"}
        with pytest.raises(ValueError, match="Bolivia_1"):
            require_same_gated_chips(CHIP_SPLITS, moved, CONFIG.splits)


class TestGateConfig:
    def test_repo_config_pins_the_thresholds_fixed_before_the_first_gate_run(self):
        config = load_gate_config(REPO_CONFIG)
        assert config.splits == ("bolivia", "test")
        assert config.bootstrap_resamples == 1000
        assert config.confidence == 0.95
        assert config.margin == 0.0
        assert config.baseline_version == "1"
