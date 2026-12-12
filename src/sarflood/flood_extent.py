"""Flood extent: a Scene's Water mask minus JRC Permanent water, as polygons (ADR 0001).

Derived after prediction from the stored Water mask, so the model never sees it. Flood
regions smaller than the minimum mapping unit are dropped before polygons are made: the
speckle of a pixel classifier would otherwise give millions of one-pixel polygons.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml
from affine import Affine
from rasterio.features import shapes, sieve

from sarflood.data.patch_tables import AppendOnlyTable
from sarflood.infer import ScenePredictionRecord
from sarflood.ingest.jrc_gsw import GSW_VERSION
from sarflood.models.pyfunc import NO_DATA, WATER
from sarflood.spark_schema import column_definitions

FLOOD, NOT_FLOOD = 1, 0  # and NO_DATA (255) where the Water mask has no data
CONNECTIVITY = 4  # edge neighbours only: 8 would give self-touching, invalid polygons
# GEOGRAPHY reads each edge as a great-circle arc. Over 100 pixels (about 1 km) the arc bows
# a few centimetres from the pixel edge; over 30 km it bows more than a pixel.
MAX_EDGE_PX = 100


@dataclass(frozen=True)
class FloodExtentConfig:
    min_occurrence: int  # GSW occurrence (%) at or above which water is Permanent water
    min_mapping_unit_px: int  # smaller flood regions are dropped

    def __post_init__(self) -> None:
        if not 1 <= self.min_occurrence <= 100:
            raise ValueError(f"min_occurrence must be in 1..100, got {self.min_occurrence}")
        if self.min_mapping_unit_px < 1:
            raise ValueError(
                f"min_mapping_unit_px must be at least 1, got {self.min_mapping_unit_px}"
            )


def load_flood_extent_config(path: Path) -> FloodExtentConfig:
    raw = yaml.safe_load(path.read_text())
    return FloodExtentConfig(
        min_occurrence=int(raw["permanent_water"]["min_occurrence"]),
        min_mapping_unit_px=int(raw["polygons"]["min_mapping_unit_px"]),
    )


@dataclass(frozen=True)
class MmuCalibration:
    """The columns of a `flood_calibrations` row that decide which MMU a model version uses."""

    model_name: str
    model_version: str
    permanent_water_source: str
    min_occurrence: int
    min_mapping_unit_px: int
    calibrated_at: datetime


@dataclass(frozen=True)
class MinMappingUnits:
    """The settings each model version's Flood extent is derived under: the config, with the
    MMU of the version's latest calibration under the same Permanent water settings, if any."""

    config: FloodExtentConfig
    calibrated: dict[tuple[str, str], int]  # (model_name, model_version) -> MMU

    @classmethod
    def from_calibrations(
        cls, config: FloodExtentConfig, calibrations: Iterable[MmuCalibration]
    ) -> "MinMappingUnits":
        applicable = (
            c
            for c in calibrations
            if c.permanent_water_source == GSW_VERSION and c.min_occurrence == config.min_occurrence
        )
        calibrated = {
            (c.model_name, c.model_version): c.min_mapping_unit_px
            for c in sorted(applicable, key=lambda c: c.calibrated_at)
        }
        return cls(config, calibrated)

    def config_for(self, prediction: ScenePredictionRecord) -> FloodExtentConfig:
        key = (prediction.model_name, prediction.model_version)
        if key not in self.calibrated:
            return self.config
        return replace(self.config, min_mapping_unit_px=self.calibrated[key])

    def describe_calibrated(self) -> str:
        """The calibrated model versions and their MMU, for logs."""
        units = (f"v{version} {mmu} px" for (_, version), mmu in sorted(self.calibrated.items()))
        return ", ".join(units) or "none"


@dataclass(frozen=True)
class DerivedSettings:
    """A Scene and model version that has a `scene_flood_extent` row under these settings."""

    scene_id: str
    model_name: str
    model_version: str
    permanent_water_source: str
    min_occurrence: int
    min_mapping_unit_px: int


def pending_predictions(
    predictions: Iterable[ScenePredictionRecord],
    derived: set[DerivedSettings],
    units: MinMappingUnits,
) -> list[ScenePredictionRecord]:
    """The predictions with no Flood extent under their model version's current settings, so
    a Scene is derived again when its MMU or the config changes. Order is kept."""
    return [p for p in predictions if _settings_of(p, units.config_for(p)) not in derived]


def _settings_of(prediction: ScenePredictionRecord, config: FloodExtentConfig) -> DerivedSettings:
    return DerivedSettings(
        scene_id=prediction.scene_id,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        permanent_water_source=GSW_VERSION,
        min_occurrence=config.min_occurrence,
        min_mapping_unit_px=config.min_mapping_unit_px,
    )


@dataclass(frozen=True)
class SceneFloodExtent:
    """The Flood extent of one Water mask. Fractions are shares of the pixels with data (None
    if there are none); flood_fraction counts only the regions kept as polygons."""

    polygons: list[str]  # WKT in lon/lat, EPSG:4326
    permanent_water_fraction: float | None
    flood_fraction: float | None
    flood_extent_id: str = field(default_factory=lambda: uuid4().hex)  # joins its polygons


def derive_flood_extent(
    water_mask: np.ndarray, permanent: np.ndarray, transform: Affine, min_mapping_unit_px: int
) -> SceneFloodExtent:
    """Subtract Permanent water, drop flood regions below the minimum mapping unit, polygonise."""
    flood = remove_small_regions(flood_extent(water_mask, permanent), min_mapping_unit_px)
    valid = water_mask != NO_DATA
    return SceneFloodExtent(
        polygons=flood_polygons(flood, transform),
        permanent_water_fraction=_share_of(permanent & valid, valid),
        flood_fraction=_share_of(flood == FLOOD, valid),
    )


def _share_of(selected: np.ndarray, valid: np.ndarray) -> float | None:
    n_valid = int(valid.sum())
    return float(selected.sum() / n_valid) if n_valid else None


def flood_extent(water_mask: np.ndarray, permanent: np.ndarray) -> np.ndarray:
    """uint8 Flood extent on the Water mask's grid: water that is not Permanent water."""
    flood = np.where((water_mask == WATER) & ~permanent, FLOOD, NOT_FLOOD).astype(np.uint8)
    flood[water_mask == NO_DATA] = NO_DATA
    return flood


def remove_small_regions(flood: np.ndarray, min_pixels: int) -> np.ndarray:
    """Flood extent without the flood regions smaller than `min_pixels`; dry holes stay dry.

    GDAL's sieve merges every small region into a neighbour, so it would also fill small dry
    holes in a flood region. Taking the result AND the input keeps only the removal of flood.
    Known gap: a small flood island inside a small dry hole inside a flood region follows the
    hole into the region and is kept. It is smaller than `min_pixels` by definition.
    """
    is_flood = (flood == FLOOD).astype(np.uint8)
    sieved = sieve(is_flood, size=min_pixels, connectivity=CONNECTIVITY)
    kept = np.where(sieved.astype(bool) & is_flood.astype(bool), FLOOD, NOT_FLOOD)
    kept = kept.astype(np.uint8)
    kept[flood == NO_DATA] = NO_DATA
    return kept


def flood_polygons(flood: np.ndarray, transform: Affine) -> list[str]:
    """One WKT polygon in lon/lat per connected flood region, dry holes as inner rings.
    Edges longer than MAX_EDGE_PX pixels are split, so they read the same as GEOGRAPHY."""
    is_flood = flood == FLOOD
    regions = shapes(
        is_flood.astype(np.uint8), mask=is_flood, connectivity=CONNECTIVITY, transform=transform
    )
    max_edge_deg = MAX_EDGE_PX * abs(transform.a)
    return [_polygon_wkt(geometry["coordinates"], max_edge_deg) for geometry, _ in regions]


def _polygon_wkt(rings: list[list[tuple[float, float]]], max_edge_deg: float) -> str:
    ring_texts = (_ring_wkt(_densified(ring, max_edge_deg)) for ring in rings)
    return "POLYGON (" + ", ".join(f"({text})" for text in ring_texts) + ")"


def _densified(ring: list[tuple[float, float]], max_edge_deg: float) -> list[tuple[float, float]]:
    points = []
    for (lon0, lat0), (lon1, lat1) in pairwise(ring):
        steps = max(1, math.ceil(max(abs(lon1 - lon0), abs(lat1 - lat0)) / max_edge_deg))
        points.extend(
            (lon0 + (lon1 - lon0) * k / steps, lat0 + (lat1 - lat0) * k / steps)
            for k in range(steps)
        )
    return [*points, ring[-1]]


def _ring_wkt(ring: list[tuple[float, float]]) -> str:
    return ", ".join(f"{float(lon)!r} {float(lat)!r}" for lon, lat in ring)


@dataclass(frozen=True)
class SceneFloodExtentRecord:
    """The Flood extent of one Scene predicted by one model version, under one set of
    settings. Its polygons share its flood_extent_id; this row is their commit marker."""

    flood_extent_id: str
    scene_id: str
    model_name: str
    model_version: str
    dataset_version: str
    processing_chain_version: str
    permanent_water_source: str
    min_occurrence: int
    min_mapping_unit_px: int
    permanent_water_fraction: float | None
    flood_fraction: float | None
    n_polygons: int
    flood_area_m2: float  # geodesic, the sum of the polygons' areas
    derived_at: datetime


SCENE_FLOOD_EXTENT = AppendOnlyTable(
    name="scene_flood_extent",
    row_type=SceneFloodExtentRecord,
    comment="One row per Scene, model version and Flood extent settings; commits its polygons",
    checks={
        "permanent_water_fraction_in_unit_interval": (
            "permanent_water_fraction IS NULL OR permanent_water_fraction BETWEEN 0 AND 1"
        ),
        "flood_fraction_in_unit_interval": (
            "flood_fraction IS NULL OR flood_fraction BETWEEN 0 AND 1"
        ),
        "non_negative_flood_area": "flood_area_m2 >= 0",
        "non_negative_n_polygons": "n_polygons >= 0",
    },
)


def scene_flood_extent_record(
    prediction: ScenePredictionRecord,
    extent: SceneFloodExtent,
    config: FloodExtentConfig,
    flood_area_m2: float,
) -> SceneFloodExtentRecord:
    return SceneFloodExtentRecord(
        flood_extent_id=extent.flood_extent_id,
        scene_id=prediction.scene_id,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        dataset_version=prediction.dataset_version,
        processing_chain_version=prediction.processing_chain_version,
        permanent_water_source=GSW_VERSION,
        min_occurrence=config.min_occurrence,
        min_mapping_unit_px=config.min_mapping_unit_px,
        permanent_water_fraction=extent.permanent_water_fraction,
        flood_fraction=extent.flood_fraction,
        n_polygons=len(extent.polygons),
        flood_area_m2=flood_area_m2,
        derived_at=datetime.now(UTC),
    )


@dataclass(frozen=True)
class FloodPolygonRow:
    """One Flood extent polygon as WKT, before Spatial SQL turns it into GEOMETRY(4326)."""

    flood_extent_id: str
    scene_id: str
    model_name: str
    model_version: str
    dataset_version: str
    processing_chain_version: str
    polygon_index: int
    wkt: str


FLOOD_POLYGONS_TABLE = "flood_polygons"


def flood_polygons_create_sql(full_name: str) -> str:
    """The polygons table: FloodPolygonRow's columns, with the WKT as GEOMETRY plus its area.
    Rows count only once their scene_flood_extent row exists (join on flood_extent_id)."""
    definitions = column_definitions(FloodPolygonRow)
    lineage = [column for column in definitions if not column.startswith("wkt ")]
    columns = ",\n    ".join(
        [*lineage, "geometry GEOMETRY(4326) NOT NULL", "area_m2 DOUBLE NOT NULL"]
    )
    return (
        f"CREATE TABLE IF NOT EXISTS {full_name} (\n    {columns}\n)\n"
        "COMMENT 'Flood extent polygons; use only rows whose flood_extent_id is in "
        "scene_flood_extent'\n"
        "TBLPROPERTIES ('delta.appendOnly' = 'true')"
    )


def flood_polygon_rows(
    prediction: ScenePredictionRecord, extent: SceneFloodExtent
) -> list[FloodPolygonRow]:
    return [
        FloodPolygonRow(
            flood_extent_id=extent.flood_extent_id,
            scene_id=prediction.scene_id,
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            dataset_version=prediction.dataset_version,
            processing_chain_version=prediction.processing_chain_version,
            polygon_index=index,
            wkt=wkt,
        )
        for index, wkt in enumerate(extent.polygons)
    ]
