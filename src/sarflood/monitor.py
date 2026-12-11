"""Drift monitoring: input drift (PSI per channel) and prediction drift (water fraction).

Input drift compares Chip-path histograms with the Champion's Drift reference. It warns on a
Drift window, the pooled histogram of the last N Scenes, not on one Scene (ADR 0002): one
Scene's histogram mostly shows what the Scene contains. Per-Scene PSI is kept for the
dashboard. Prediction drift checks each Scene's water fraction against fixed bounds. It uses
the Water mask, never Flood extent, so a change in the JRC layer cannot raise a drift alert
(ADR 0001).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from sarflood.data.patch_tables import AppendOnlyTable
from sarflood.drift_reference import BackscatterHistogram
from sarflood.infer import ScenePredictionRecord
from sarflood.preprocess.chips import CHANNELS, ChipPathConfig, apply_chip_path

PSI_EPSILON = 1e-4  # floor on bin shares, so an empty bin on one side gives a finite PSI

ChannelPsi = dict[str, float]  # channel name (vv, vh) -> PSI against the Drift reference


@dataclass(frozen=True)
class MonitoringConfig:
    drift_window_size: int
    psi_warn_threshold: float  # on the pooled PSI of a Drift window
    water_fraction_min: float
    water_fraction_max: float

    def __post_init__(self) -> None:
        if self.drift_window_size < 1:
            raise ValueError(f"drift_window_size must be at least 1, got {self.drift_window_size}")
        if self.psi_warn_threshold <= 0:
            raise ValueError(f"psi_warn_threshold must be positive, got {self.psi_warn_threshold}")
        if not 0 <= self.water_fraction_min < self.water_fraction_max <= 1:
            raise ValueError(
                "need 0 <= water_fraction_min < water_fraction_max <= 1, got "
                f"{self.water_fraction_min}, {self.water_fraction_max}"
            )

    def is_input_drift(self, channel_psi: ChannelPsi) -> bool:
        return max(channel_psi.values()) > self.psi_warn_threshold

    def is_prediction_drift(self, water_fraction: float | None) -> bool:
        if water_fraction is None:
            return False
        return not self.water_fraction_min <= water_fraction <= self.water_fraction_max


def load_monitoring_config(path: Path) -> MonitoringConfig:
    raw = yaml.safe_load(path.read_text())
    input_drift, prediction_drift = raw["input_drift"], raw["prediction_drift"]
    return MonitoringConfig(
        drift_window_size=int(input_drift["drift_window_size"]),
        psi_warn_threshold=float(input_drift["psi_warn_threshold"]),
        water_fraction_min=float(prediction_drift["water_fraction_min"]),
        water_fraction_max=float(prediction_drift["water_fraction_max"]),
    )


@dataclass(frozen=True)
class SceneInputDrift:
    """A Scene's Chip-path histogram and its PSI per channel (None if no valid pixel)."""

    histogram: BackscatterHistogram
    channel_psi: ChannelPsi | None


@dataclass(frozen=True)
class SceneDriftRecord:
    """Input and prediction drift of one Scene predicted by one model version. The histogram
    counts are kept so Drift windows can pool them. Drift values are None if the Scene has no
    valid pixel."""

    scene_id: str
    model_name: str
    model_version: str
    dataset_version: str
    processing_chain_version: str
    predicted_at: datetime
    psi_vv: float | None
    psi_vh: float | None
    counts_vv: list[int]  # on the bins of the model version's Drift reference
    counts_vh: list[int]
    water_fraction: float | None
    water_fraction_min: float
    water_fraction_max: float
    prediction_drift_warn: bool
    measured_at: datetime


SCENE_DRIFT = AppendOnlyTable(
    name="scene_drift",
    row_type=SceneDriftRecord,
    comment="One row per Scene and model version: PSI and histogram per channel, water fraction",
    checks={"psi_not_negative": "psi_vv IS NULL OR (psi_vv >= 0 AND psi_vh >= 0)"},
)


@dataclass(frozen=True)
class DriftWindowRecord:
    """Input drift of one Drift window: the pooled histogram of the last N Scenes predicted by
    one model version, against its Drift reference (ADR 0002)."""

    model_name: str
    model_version: str
    dataset_version: str
    window_size: int
    scene_ids: list[str]  # in prediction order
    processing_chain_versions: list[str]
    first_predicted_at: datetime
    last_predicted_at: datetime
    psi_vv: float
    psi_vh: float
    psi_warn_threshold: float
    input_drift_warn: bool
    measured_at: datetime


DRIFT_WINDOWS = AppendOnlyTable(
    name="drift_windows",
    row_type=DriftWindowRecord,
    comment="One row per Drift window measured: pooled PSI per channel of the last N Scenes",
    checks={"window_holds_its_scenes": "window_size = size(scene_ids)"},
)


def drift_record(
    prediction: ScenePredictionRecord, scene: SceneInputDrift, config: MonitoringConfig
) -> SceneDriftRecord:
    """The `scene_drift` row for a Scene prediction and its input drift."""
    psi_by_channel = scene.channel_psi or {}
    counts_vv, counts_vh = scene.histogram.counts.tolist()
    return SceneDriftRecord(
        scene_id=prediction.scene_id,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        dataset_version=prediction.dataset_version,
        processing_chain_version=prediction.processing_chain_version,
        predicted_at=prediction.predicted_at,
        psi_vv=psi_by_channel.get("vv"),
        psi_vh=psi_by_channel.get("vh"),
        counts_vv=counts_vv,
        counts_vh=counts_vh,
        water_fraction=prediction.water_fraction,
        water_fraction_min=config.water_fraction_min,
        water_fraction_max=config.water_fraction_max,
        prediction_drift_warn=config.is_prediction_drift(prediction.water_fraction),
        measured_at=datetime.now(UTC),
    )


def drift_window_record(
    reference: BackscatterHistogram, window: list[SceneDriftRecord], config: MonitoringConfig
) -> DriftWindowRecord:
    """The `drift_windows` row for the Scenes of one Drift window, all from one model version."""
    if len(window) != config.drift_window_size:
        raise ValueError(
            f"a Drift window holds {config.drift_window_size} Scenes, got {len(window)}"
        )
    if len({(scene.model_name, scene.model_version) for scene in window}) != 1:
        raise ValueError("a Drift window holds Scenes of one model version only")
    scenes = sorted(window, key=lambda scene: scene.predicted_at)
    histograms = [_histogram(scene, reference.bin_edges) for scene in scenes]
    channel_psi = input_drift(reference, pool(reference, histograms))
    if channel_psi is None:
        raise ValueError("the Drift window has no valid pixel")
    first, last = scenes[0], scenes[-1]
    return DriftWindowRecord(
        model_name=first.model_name,
        model_version=first.model_version,
        dataset_version=first.dataset_version,
        window_size=len(scenes),
        scene_ids=[scene.scene_id for scene in scenes],
        processing_chain_versions=sorted({scene.processing_chain_version for scene in scenes}),
        first_predicted_at=first.predicted_at,
        last_predicted_at=last.predicted_at,
        psi_vv=channel_psi["vv"],
        psi_vh=channel_psi["vh"],
        psi_warn_threshold=config.psi_warn_threshold,
        input_drift_warn=config.is_input_drift(channel_psi),
        measured_at=datetime.now(UTC),
    )


def _histogram(scene: SceneDriftRecord, bin_edges: np.ndarray) -> BackscatterHistogram:
    counts = np.array([scene.counts_vv, scene.counts_vh], dtype=np.int64)
    return BackscatterHistogram(bin_edges=bin_edges, counts=counts)


def pool(
    reference: BackscatterHistogram, scenes: list[BackscatterHistogram]
) -> BackscatterHistogram:
    """The Scenes' summed histogram. Summing weights each Scene by its valid pixels (ADR 0002)."""
    if any(not np.array_equal(scene.bin_edges, reference.bin_edges) for scene in scenes):
        raise ValueError("a Scene histogram and the Drift reference have different bins")
    if any(scene.counts.shape != reference.counts.shape for scene in scenes):
        raise ValueError("a Scene histogram and the Drift reference have different shapes")
    return BackscatterHistogram(
        bin_edges=reference.bin_edges, counts=sum(scene.counts for scene in scenes)
    )


def input_drift(reference: BackscatterHistogram, scene: BackscatterHistogram) -> ChannelPsi | None:
    """PSI per channel of the Scene against the Drift reference; None if the Scene is empty."""
    if not np.array_equal(reference.bin_edges, scene.bin_edges):
        raise ValueError("the Scene histogram and the Drift reference have different bins")
    if scene.counts.sum() == 0:
        return None
    return {
        channel: psi(reference.counts[index], scene.counts[index])
        for index, channel in enumerate(CHANNELS)
    }


def scene_histogram(
    strips: Iterable[np.ndarray], chip_path: ChipPathConfig, reference: BackscatterHistogram
) -> BackscatterHistogram:
    """The Scene's per-channel histogram after the Chip path, on the bins of the reference.

    `strips` are (2, rows, cols) sigma0-dB pieces of one Scene, so a large Scene never has to
    be in memory at once; a small Scene can be passed as one strip.
    """
    histogram = BackscatterHistogram(
        bin_edges=reference.bin_edges.copy(), counts=np.zeros_like(reference.counts)
    )
    for db in strips:
        histogram.add(*apply_chip_path(db, chip_path))
    return histogram


def psi(reference_counts: np.ndarray, scene_counts: np.ndarray) -> float:
    """Population stability index of two histograms over the same bins."""
    reference = _shares(reference_counts)
    scene = _shares(scene_counts)
    return float(np.sum((scene - reference) * np.log(scene / reference)))


def _shares(counts: np.ndarray) -> np.ndarray:
    return np.maximum(counts / counts.sum(), PSI_EPSILON)


@dataclass(frozen=True)
class PsiCalibration:
    """A PSI warn threshold set from held-out Chips, and how it would have behaved."""

    threshold: float
    false_warn_rate: float  # share of held-out windows above the threshold
    detection_rate: float  # share of the same windows, shifted on purpose, above the threshold


def calibrate_psi_threshold(
    held_out_psi: list[float], shifted_psi: list[float], quantile: float
) -> PsiCalibration:
    """The threshold below which `quantile` of held-out Chips fall.

    Each value is the highest channel PSI of a Drift window of held-out Chips, as
    `input_drift_warn` uses it. Held-out Chips come from the training data source but not the
    training Patches, so their spread is what PSI looks like without drift.
    """
    if not held_out_psi:
        raise ValueError("no held-out Chip PSI values to calibrate on")
    threshold = float(np.quantile(held_out_psi, quantile, method="inverted_cdf"))
    return PsiCalibration(
        threshold=threshold,
        false_warn_rate=_share_above(held_out_psi, threshold),
        detection_rate=_share_above(shifted_psi, threshold),
    )


def _share_above(values: list[float], threshold: float) -> float:
    return float(np.mean(np.asarray(values) > threshold)) if values else 0.0


def pooled_psi(reference: BackscatterHistogram, scenes: list[BackscatterHistogram]) -> float:
    """Highest channel PSI of the Scenes' summed histogram: the input drift of a Drift window.

    Summing counts weights each Scene by its number of valid pixels (ADR 0002).
    """
    channel_psi = input_drift(reference, pool(reference, scenes))
    if channel_psi is None:
        raise ValueError("the Drift window has no valid pixel")
    return max(channel_psi.values())


def sample_drift_windows(
    n_scenes: int, window_size: int, n_windows: int, seed: int
) -> list[list[int]]:
    """Random Drift windows for calibration: each is `window_size` distinct Scene indices."""
    if window_size > n_scenes:
        raise ValueError(f"window of {window_size} Scenes, but only {n_scenes} Scenes")
    rng = np.random.default_rng(seed)
    return [
        rng.choice(n_scenes, size=window_size, replace=False).tolist() for _ in range(n_windows)
    ]


def sample_event_windows(
    events: list[str], window_size: int, n_windows: int, seed: int
) -> list[list[int]]:
    """Drift windows that each hold Scenes of a single Event, as when one Activation's Products
    are predicted together. Each window picks an Event with enough Scenes, all equally likely."""
    by_event: dict[str, list[int]] = {}
    for index, event in enumerate(events):
        by_event.setdefault(event, []).append(index)
    eligible = sorted(event for event, members in by_event.items() if len(members) >= window_size)
    if not eligible:
        raise ValueError(f"no Event has {window_size} Scenes")
    rng = np.random.default_rng(seed)
    return [
        rng.choice(by_event[rng.choice(eligible)], size=window_size, replace=False).tolist()
        for _ in range(n_windows)
    ]
