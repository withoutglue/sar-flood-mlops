"""Per-channel backscatter histograms: the Drift reference of a model's training Patches.

Histograms are over Chip-path values in [0, 1], not dB, so incoming Scenes are compared after
the same Chip path. Fixed bins let histograms from many Patches simply add up.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from sarflood.preprocess.chips import CHANNELS, LABEL_NO_DATA

DEFAULT_BINS = 100
ARTIFACT_NAME = "drift_reference.json"  # in the MLflow run of every logged model


@dataclass
class BackscatterHistogram:
    bin_edges: np.ndarray  # (n_bins + 1,) over [0, 1]
    counts: np.ndarray  # (channels, n_bins) int64

    @classmethod
    def empty(cls, n_bins: int = DEFAULT_BINS) -> "BackscatterHistogram":
        return cls(
            bin_edges=np.linspace(0.0, 1.0, n_bins + 1),
            counts=np.zeros((len(CHANNELS), n_bins), dtype=np.int64),
        )

    @classmethod
    def of_patches(cls, patches: Iterable[tuple[np.ndarray, np.ndarray]]) -> "BackscatterHistogram":
        """The histogram of the valid pixels of stored (image, label) Patches."""
        histogram = cls.empty()
        for image, label in patches:
            histogram.add(image, valid_patch_pixels(image, label))
        return histogram

    def add(self, image: np.ndarray, valid: np.ndarray) -> None:
        """Count the valid pixels of one (channels, rows, cols) Chip-path image."""
        for channel, band in enumerate(image):
            counts, _ = np.histogram(band[valid], bins=self.bin_edges)
            self.counts[channel] += counts

    def to_dict(self) -> dict:
        return {
            "channels": list(CHANNELS),
            "bin_edges": self.bin_edges.tolist(),
            "counts": self.counts.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BackscatterHistogram":
        return cls(
            bin_edges=np.array(data["bin_edges"], dtype=float),
            counts=np.array(data["counts"], dtype=np.int64),
        )


def valid_patch_pixels(image: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Pixels of a stored Patch that had backscatter.

    The Chip path stores a no-data pixel as label -1 with 0 in every channel. An unlabelled
    pixel with backscatter is kept unless it is clipped to 0 in both channels.
    """
    no_data = (label == LABEL_NO_DATA) & (image == 0).all(axis=0)
    return ~no_data
