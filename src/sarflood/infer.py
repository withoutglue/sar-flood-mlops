"""Batch inference on one Scene: Tiles through the Champion, a stitched Water mask, a summary.

Every summary row carries `model_version`, `dataset_version` and `processing_chain_version`,
so the Scenes to recompute after a rollback or a Raw path change can be found.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio

from sarflood.data.patch_tables import AppendOnlyTable
from sarflood.models.pyfunc import NO_DATA, WATER
from sarflood.preprocess.tiles import cut_tiles, stitch_tiles
from sarflood.scene import SCENE_SUFFIXES, Scene, scene_id

TILE_SIZE = 256
BATCH_SIZE = 16  # Tiles per model call; bounds memory on large Scenes
WATER_MASK_DIR = "water_mask"

Predictor = Callable[[np.ndarray], np.ndarray]  # (N, 2, T, T) float32 dB -> (N, T, T) uint8


@dataclass(frozen=True)
class ChampionLineage:
    model_name: str  # full UC name
    model_version: str
    dataset_version: str  # the Dataset version the Champion was trained on


@dataclass(frozen=True)
class ScenePredictionRecord:
    """One Scene predicted by one model version. Fractions are shares of the Scene area,
    except water_fraction, which is a share of the pixels with data (None if there are none)."""

    scene_id: str
    scene_path: str
    water_mask_path: str
    rows: int
    cols: int
    valid_fraction: float
    water_fraction: float | None
    model_name: str
    model_version: str
    dataset_version: str
    processing_chain_version: str
    predicted_at: datetime


SCENE_PREDICTIONS = AppendOnlyTable(
    name="scene_predictions",
    row_type=ScenePredictionRecord,
    comment="One row per Scene and model version: Water mask path, water fraction, lineage",
    checks={
        "valid_fraction_in_unit_interval": "valid_fraction BETWEEN 0 AND 1",
        "water_fraction_in_unit_interval": (
            "water_fraction IS NULL OR water_fraction BETWEEN 0 AND 1"
        ),
    },
)


def scenes_to_predict(landing_files: Iterable[Path], processed_scene_ids: set[str]) -> list[Path]:
    """GeoTIFFs in `landing/` that the current Champion has not processed, sorted by path."""
    return sorted(
        path
        for path in landing_files
        if path.suffix.lower() in SCENE_SUFFIXES and scene_id(path) not in processed_scene_ids
    )


def scenes_to_rerun(
    rolled_back_predictions: Iterable[tuple[str, str]], processed_scene_ids: set[str]
) -> list[Path]:
    """Scenes a rolled-back version predicted, given as (scene_id, scene_path) from their
    summary rows, that the current Champion has not processed, sorted by path."""
    return sorted(
        {Path(path) for scene, path in rolled_back_predictions if scene not in processed_scene_ids}
    )


def predict_scene(
    predict: Predictor, scene: Scene, tile_size: int = TILE_SIZE, batch_size: int = BATCH_SIZE
) -> np.ndarray:
    """The Scene's (rows, cols) uint8 Water mask: 1 water, 0 not water, 255 no data.

    The Scene is read one strip of Tiles at a time, so memory holds one strip of backscatter
    and the uint8 mask, never the whole float32 Scene.
    """
    mask = np.empty(scene.shape, dtype=np.uint8)
    for strip in scene.strips(rows=tile_size):
        strip_rows = strip.db.shape[1]
        mask[strip.first_row : strip.first_row + strip_rows] = _predict_strip(
            predict, strip.db, tile_size, batch_size
        )
    return mask


def _predict_strip(
    predict: Predictor, db: np.ndarray, tile_size: int, batch_size: int
) -> np.ndarray:
    tiles = cut_tiles(db, tile_size)
    tile_masks = np.concatenate(
        [predict(tiles[start : start + batch_size]) for start in range(0, len(tiles), batch_size)]
    )
    return stitch_tiles(tile_masks, db.shape[1:])


def water_mask_path(predictions_root: Path, lineage: ChampionLineage, scene: str) -> Path:
    return predictions_root / WATER_MASK_DIR / f"v{lineage.model_version}" / f"{scene}.tif"


def write_water_mask(path: Path, mask: np.ndarray, scene: Scene) -> Path:
    """A one-band uint8 GeoTIFF on the Scene's grid, with 255 declared as no data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = mask.shape
    profile = {
        "driver": "GTiff",
        "count": 1,
        "height": rows,
        "width": cols,
        "dtype": "uint8",
        "crs": scene.crs,
        "transform": scene.transform,
        "nodata": NO_DATA,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(mask, 1)
    return path


def prediction_record(
    scene: Scene, mask: np.ndarray, lineage: ChampionLineage, mask_path: Path
) -> ScenePredictionRecord:
    """The `scene_predictions` row for one predicted Scene and its written Water mask."""
    valid = mask != NO_DATA
    n_valid = int(valid.sum())
    rows, cols = mask.shape
    return ScenePredictionRecord(
        scene_id=scene.scene_id,
        scene_path=str(scene.path),
        water_mask_path=str(mask_path),
        rows=rows,
        cols=cols,
        valid_fraction=float(valid.mean()),
        water_fraction=float((mask == WATER).sum() / n_valid) if n_valid else None,
        model_name=lineage.model_name,
        model_version=lineage.model_version,
        dataset_version=lineage.dataset_version,
        processing_chain_version=scene.processing_chain_version,
        predicted_at=datetime.now(UTC),
    )
