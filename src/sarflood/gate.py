"""The Evaluation gate: promote a Challenger only when it beats the Champion and the Baseline.

On each gated split (the Bolivia set and the Test split), Chips are resampled with
replacement, and the same resample is used for both models (paired bootstrap). The statistic
is the pooled IoU of the Challenger minus that of the Champion, with confusion counts summed
over the resampled Chips. A split passes when the lower bound of the CI of that difference is
above the margin and the Challenger's pooled IoU is above the Baseline's. The Challenger is
promoted only when every gated split passes.

With 15 Bolivia Chips the gate has little power: "not promoted" means no evidence of
improvement, not evidence that the Challenger is worse.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from sarflood.evaluate import ChipScore, ConfusionCounts


@dataclass(frozen=True)
class GateConfig:
    splits: tuple[str, ...]
    bootstrap_resamples: int
    confidence: float
    margin: float
    seed: int
    baseline_version: str


def load_gate_config(path: Path) -> GateConfig:
    raw = yaml.safe_load(path.read_text())
    return GateConfig(
        splits=tuple(str(split) for split in raw["splits"]),
        bootstrap_resamples=int(raw["bootstrap_resamples"]),
        confidence=float(raw["confidence"]),
        margin=float(raw["margin"]),
        seed=int(raw["seed"]),
        baseline_version=str(raw["baseline_version"]),
    )


@dataclass(frozen=True)
class GateScores:
    """Per-Chip scores of the three models on the same Chips."""

    challenger: list[ChipScore]
    champion: list[ChipScore]
    baseline: list[ChipScore]


@dataclass(frozen=True)
class SplitVerdict:
    split: str
    n_chips: int
    challenger_iou: float
    champion_iou: float
    baseline_iou: float
    diff_ci_low: float  # CI of challenger_iou - champion_iou
    diff_ci_high: float
    undefined_resamples: int  # no water in label or prediction: left out of the CI
    beats_champion: bool
    beats_baseline: bool

    @property
    def passed(self) -> bool:
        return self.beats_champion and self.beats_baseline


@dataclass(frozen=True)
class GateDecision:
    verdicts: list[SplitVerdict]

    @property
    def promote(self) -> bool:
        return bool(self.verdicts) and all(verdict.passed for verdict in self.verdicts)

    def verdict(self, split: str) -> SplitVerdict:
        return next(verdict for verdict in self.verdicts if verdict.split == split)


def require_same_gated_chips(
    challenger_splits: dict[str, str], champion_splits: dict[str, str], gated: tuple[str, ...]
) -> None:
    """Refuse when the two models' Dataset versions put different Chips in the gated splits.

    Arguments map chip_id to split. The versions may differ elsewhere (a released Label batch
    adds train Chips), but a gated Chip must be gated in both, in the same split, so neither
    model trained or selected on it.
    """
    challenger, champion = (
        {(chip, split) for chip, split in splits.items() if split in gated}
        for splits in (challenger_splits, champion_splits)
    )
    differing = sorted({chip for chip, _ in challenger ^ champion})
    if differing:
        raise ValueError(f"gated Chips differ between the Dataset versions: {differing}")


def decide_gate(scores: GateScores, config: GateConfig) -> GateDecision:
    rng = np.random.default_rng(config.seed)
    return GateDecision([_split_verdict(scores, split, config, rng) for split in config.splits])


def _split_verdict(
    scores: GateScores, split: str, config: GateConfig, rng: np.random.Generator
) -> SplitVerdict:
    roles = (scores.challenger, scores.champion, scores.baseline)
    challenger, champion, baseline = (_counts_by_chip(role, split) for role in roles)
    chip_ids = _same_chips(split, challenger, champion, baseline)
    challenger_counts, champion_counts, baseline_counts = (
        _count_matrix(role, chip_ids) for role in (challenger, champion, baseline)
    )
    ci = paired_bootstrap_ci(challenger_counts, champion_counts, config, rng)
    challenger_iou = float(_pooled_iou(challenger_counts.sum(axis=0)))
    baseline_iou = float(_pooled_iou(baseline_counts.sum(axis=0)))
    return SplitVerdict(
        split=split,
        n_chips=len(chip_ids),
        challenger_iou=challenger_iou,
        champion_iou=float(_pooled_iou(champion_counts.sum(axis=0))),
        baseline_iou=baseline_iou,
        diff_ci_low=ci.low,
        diff_ci_high=ci.high,
        undefined_resamples=ci.undefined_resamples,
        beats_champion=bool(ci.low > config.margin),
        beats_baseline=bool(challenger_iou > baseline_iou),
    )


@dataclass(frozen=True)
class BootstrapCI:
    low: float  # NaN when every resample is undefined, so the gate cannot pass
    high: float
    undefined_resamples: int


def paired_bootstrap_ci(
    challenger: np.ndarray, champion: np.ndarray, config: GateConfig, rng: np.random.Generator
) -> BootstrapCI:
    """CI of the pooled IoU difference. Inputs are (chips, 3) arrays of [tp, fp, fn]."""
    n_chips = len(challenger)
    # Row r says how often each Chip is drawn in resample r: the same draw for both models.
    draws = rng.multinomial(n_chips, np.full(n_chips, 1 / n_chips), size=config.bootstrap_resamples)
    differences = _pooled_iou(draws @ challenger) - _pooled_iou(draws @ champion)
    defined = differences[~np.isnan(differences)]
    undefined = len(differences) - len(defined)
    if not len(defined):
        return BootstrapCI(float("nan"), float("nan"), undefined)
    tail = (1 - config.confidence) / 2
    low, high = np.quantile(defined, [tail, 1 - tail])
    return BootstrapCI(float(low), float(high), undefined)


def _same_chips(split: str, *roles: dict[str, ConfusionCounts]) -> list[str]:
    """The Chip IDs all models were scored on; a paired bootstrap needs the same Chips."""
    chip_sets = [set(role) for role in roles]
    if not chip_sets[0]:
        raise ValueError(f"no Challenger scores on split {split!r}")
    differing = set.union(*chip_sets) - set.intersection(*chip_sets)
    if differing:
        raise ValueError(f"{split}: Chips not scored for every model: {sorted(differing)}")
    return sorted(chip_sets[0])


def _counts_by_chip(scores: list[ChipScore], split: str) -> dict[str, ConfusionCounts]:
    return {score.chip_id: score.counts for score in scores if score.split == split}


def _count_matrix(counts: dict[str, ConfusionCounts], chip_ids: list[str]) -> np.ndarray:
    rows = [counts[chip_id] for chip_id in chip_ids]
    return np.array([[row.tp, row.fp, row.fn] for row in rows], dtype=float)


def _pooled_iou(tp_fp_fn: np.ndarray) -> np.ndarray:
    """IoU from summed [tp, fp, fn] along the last axis; NaN where there is no water at all."""
    tp = tp_fp_fn[..., 0]
    union = tp_fp_fn.sum(axis=-1)
    return np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
