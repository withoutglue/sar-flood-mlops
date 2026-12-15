"""Score a model per Chip on the Patch windows of a Dataset version.

Each Chip is read once in sigma0 dB and cut into its Patch windows; every Patch goes through
the model's pyfunc, so the model sees the Patch size it trained on. Pixels without
backscatter are ignored, as in the Patches. Rows are `patches` rows joined with the Chip's
`s1_path` and `label_path`, grouped by Chip.
"""

from collections.abc import Callable, Iterable
from itertools import groupby
from operator import attrgetter
from typing import Any

import numpy as np
import rasterio

from sarflood.evaluate import (
    ChipScore,
    PatchPrediction,
    ignore_pixels_without_backscatter,
    score_chips,
)
from sarflood.preprocess.chips import Window

PatchRow = Any  # a Spark Row with chip_id, split, row_off, col_off, patch_size, s1_path, label_path
Predictor = Callable[[np.ndarray], np.ndarray]  # (N, 2, S, S) float32 dB -> (N, S, S) mask


def score_patches(predict: Predictor, rows: Iterable[PatchRow]) -> list[ChipScore]:
    """Per-Chip scores of one model; rows must be grouped by Chip."""
    scores: list[ChipScore] = []
    for _, chip_rows in groupby(rows, key=attrgetter("chip_id")):
        backscatter, labels, chip = chip_patches(list(chip_rows))
        water_masks = np.asarray(predict(backscatter))
        predictions = (
            PatchPrediction(chip.chip_id, chip.split, water_mask, label)
            for water_mask, label in zip(water_masks, labels, strict=True)
        )
        scores.extend(score_chips(predictions))
    return scores


def chip_patches(rows: list[PatchRow]) -> tuple[np.ndarray, list[np.ndarray], PatchRow]:
    """One Chip's Patches: (patches, 2, size, size) float32 dB, their labels and the Chip row."""
    chip = rows[0]
    db, label = read_chip(chip)
    windows = [Window(row.row_off, row.col_off, row.patch_size) for row in rows]
    backscatter = np.stack([db[(slice(None), *window.slices)] for window in windows])
    return backscatter, [label[window.slices] for window in windows], chip


def read_chip(chip: PatchRow) -> tuple[np.ndarray, np.ndarray]:
    """(2, rows, cols) float32 sigma0 dB and the (rows, cols) int16 hand label, with
    pixels without backscatter ignored as in the Patches."""
    with rasterio.open(chip.s1_path) as dataset:
        db = dataset.read().astype(np.float32)
    with rasterio.open(chip.label_path) as dataset:
        label = dataset.read(1).astype(np.int16)
    if label.shape != db.shape[1:]:
        raise ValueError(f"{chip.chip_id}: label {label.shape} != Chip {db.shape[1:]}")
    return db, ignore_pixels_without_backscatter(label, db)
