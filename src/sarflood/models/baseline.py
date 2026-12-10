"""The Baseline: one Otsu threshold on VH, fit on the training Patches.

The threshold is fit once on the pooled VH histogram of the training Patches, not per image:
per-image Otsu splits the one-peak histogram of an all-land Tile and marks land as water.
It works on Chip-path VH (clipped, scaled dB), which keeps the order of dB values.
"""

from dataclasses import dataclass

import numpy as np

from sarflood.drift_reference import BackscatterHistogram
from sarflood.preprocess.chips import CHANNELS

VH = CHANNELS.index("vh")


@dataclass(frozen=True)
class OtsuBaseline:
    vh_threshold: float  # Chip-path VH value; below it is water

    @classmethod
    def fit(cls, histogram: BackscatterHistogram) -> "OtsuBaseline":
        return cls(otsu_threshold(histogram.counts[VH], histogram.bin_edges))

    def predict_water(self, images: np.ndarray) -> np.ndarray:
        """(N, channels, rows, cols) Chip-path images to (N, rows, cols) bool, True = water."""
        return images[:, VH] < self.vh_threshold


def otsu_threshold(counts: np.ndarray, bin_edges: np.ndarray) -> float:
    """The bin edge that maximises the between-class variance of the histogram."""
    total = counts.sum()
    if total == 0:
        raise ValueError("cannot fit Otsu on an empty histogram")
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    share = counts / total
    below_weight = np.cumsum(share)[:-1]
    below_sum = np.cumsum(share * centers)[:-1]
    mean = below_sum[-1] + share[-1] * centers[-1]
    weights = below_weight * (1 - below_weight)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.where(weights > 0, (mean * below_weight - below_sum) ** 2 / weights, 0.0)
    return float(bin_edges[np.argmax(between) + 1])
