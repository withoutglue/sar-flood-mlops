"""Bundle job task: Flood extent polygons and flood area for every predicted Scene.

    flood_extent.py CATALOG SCHEMA FLOOD_EXTENT_CONFIG

Runs after batch inference. For each `scene_predictions` row with no `scene_flood_extent` row
under the current settings: read its Water mask, take JRC GSW Permanent water on the Scene grid
(GSW tiles cached in the `raw` Volume), subtract it, drop flood regions below the minimum
mapping unit and make polygons. Spatial SQL turns them into `GEOMETRY(4326)` with a geodesic
area in `flood_polygons`; then one `scene_flood_extent` row commits them with the flood area.
Scenes predicted before this task existed are covered on its first run.

A Water mask that cannot be read is skipped; the other Scenes still run, then the task fails
and names the skipped ones, as batch inference does with rejected files.

The `scene_summary` view puts each Scene's flood area under the current settings next to its
water fraction.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyspark.sql import SparkSession
from rasterio.errors import RasterioIOError
from rasterio.transform import array_bounds

from sarflood.flood_extent import (
    FLOOD_POLYGONS_TABLE,
    SCENE_FLOOD_EXTENT,
    FloodExtentConfig,
    FloodPolygonRow,
    SceneFloodExtent,
    SceneFloodExtentRecord,
    derive_flood_extent,
    flood_polygon_rows,
    flood_polygons_create_sql,
    load_flood_extent_config,
    scene_flood_extent_record,
)
from sarflood.infer import SCENE_PREDICTIONS, ScenePredictionRecord
from sarflood.ingest.http import HTTP
from sarflood.ingest.jrc_gsw import (
    GSW_VERSION,
    cache_gsw_tiles,
    gsw_cache_dir,
    gsw_tiles_covering,
    permanent_water,
)
from sarflood.scene import EXPECTED_EPSG
from sarflood.spark_schema import ddl_for
from sarflood.storage import UcSchema, Volume

SCENE_SUMMARY_VIEW = "scene_summary"


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    config = load_flood_extent_config(args.flood_extent_config)
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    tables = FloodTables(spark, uc_schema)
    tables.create_if_missing(config)

    pending = tables.predictions_without_flood_extent(config)
    print(
        f"{len(pending)} Scene prediction(s) without Flood extent "
        f"({GSW_VERSION}, occurrence >= {config.min_occurrence}, "
        f"min mapping unit {config.min_mapping_unit_px} px)"
    )
    deriver = FloodExtentDeriver(config, gsw_cache_dir(uc_schema.volume_path(Volume.RAW)))
    derive_pending(pending, deriver, tables)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("flood_extent_config", type=Path)
    return parser.parse_args()


def derive_pending(
    pending: list[ScenePredictionRecord], deriver: "FloodExtentDeriver", tables: "FloodTables"
) -> None:
    """Derive and record each Scene; fail after the last one if any Water mask was unreadable."""
    unreadable = []
    for prediction in pending:
        try:
            extent = deriver.derive(prediction)
        except RasterioIOError as error:
            print(f"SKIPPED {prediction.scene_id} v{prediction.model_version}: {error}")
            unreadable.append(prediction.water_mask_path)
            continue
        record = tables.record(prediction, extent, deriver.config)
        print(_report(prediction, record))
    if unreadable:
        raise RuntimeError(f"{len(unreadable)} Water mask(s) could not be read: {unreadable}")


def _report(prediction: ScenePredictionRecord, record: SceneFloodExtentRecord) -> str:
    return (
        f"{record.scene_id} v{record.model_version}: flood area {record.flood_area_m2:.0f} m2, "
        f"{record.n_polygons} polygon(s), water fraction {prediction.water_fraction}, "
        f"permanent {record.permanent_water_fraction}, flood {record.flood_fraction}"
    )


class FloodExtentDeriver:
    """Derives a Scene's Flood extent from its stored Water mask and cached GSW tiles."""

    def __init__(self, config: FloodExtentConfig, gsw_cache: Path) -> None:
        self.config = config
        self._gsw_cache = gsw_cache

    def derive(self, prediction: ScenePredictionRecord) -> SceneFloodExtent:
        with rasterio.open(prediction.water_mask_path) as dataset:
            _require_north_up_lon_lat(dataset)
            water_mask, transform = dataset.read(1), dataset.transform
        permanent = self._permanent_water(transform, water_mask.shape)
        return derive_flood_extent(
            water_mask, permanent, transform, self.config.min_mapping_unit_px
        )

    def _permanent_water(self, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
        west, south, east, north = array_bounds(*shape, transform)
        tiles = gsw_tiles_covering(west=west, south=south, east=east, north=north)
        paths = cache_gsw_tiles(tiles, self._gsw_cache, HTTP.fetch_bytes)
        return permanent_water(paths, transform, shape, self.config.min_occurrence)


def _require_north_up_lon_lat(dataset) -> None:
    """GSW is looked up by row and column index, which holds only on a north-up lon/lat grid.
    The Scene contract guarantees it; a Water mask that breaks it must not pass silently."""
    transform = dataset.transform
    if dataset.crs.to_epsg() != EXPECTED_EPSG or transform.b != 0 or transform.d != 0:
        raise ValueError(f"{dataset.name}: not a north-up EPSG:{EXPECTED_EPSG} grid")


class FloodTables:
    """Reads `scene_predictions`; appends to `flood_polygons` and `scene_flood_extent`."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._predictions = uc_schema.table_full_name(SCENE_PREDICTIONS.name)
        self._flood_extent = uc_schema.table_full_name(SCENE_FLOOD_EXTENT.name)
        self._polygons = uc_schema.table_full_name(FLOOD_POLYGONS_TABLE)
        self._summary_view = uc_schema.table_full_name(SCENE_SUMMARY_VIEW)

    def create_if_missing(self, config: FloodExtentConfig) -> None:
        """The two tables, and the summary view for the current settings."""
        for statement in SCENE_FLOOD_EXTENT.statements(self._flood_extent):
            self._spark.sql(statement)
        self._spark.sql(flood_polygons_create_sql(self._polygons))
        self._spark.sql(self._summary_view_sql(config))

    def predictions_without_flood_extent(
        self, config: FloodExtentConfig
    ) -> list[ScenePredictionRecord]:
        query = (
            f"SELECT p.* FROM {self._predictions} p LEFT ANTI JOIN ("
            f"SELECT * FROM {self._flood_extent} WHERE permanent_water_source = :source "
            "AND min_occurrence = :min_occurrence AND min_mapping_unit_px = :min_mapping_unit_px"
            ") f USING (scene_id, model_name, model_version) ORDER BY p.predicted_at"
        )
        params = {
            "source": GSW_VERSION,
            "min_occurrence": config.min_occurrence,
            "min_mapping_unit_px": config.min_mapping_unit_px,
        }
        rows = self._spark.sql(query, args=params).collect()
        return [ScenePredictionRecord(**row.asDict()) for row in rows]

    def record(
        self, prediction: ScenePredictionRecord, extent: SceneFloodExtent, config: FloodExtentConfig
    ) -> SceneFloodExtentRecord:
        """Polygons first, then the `scene_flood_extent` row that commits them."""
        self._append_polygons(flood_polygon_rows(prediction, extent))
        flood_area_m2 = self._flood_area_m2(extent.flood_extent_id)
        record = scene_flood_extent_record(prediction, extent, config, flood_area_m2)
        frame = self._spark.createDataFrame([asdict(record)], ddl_for(SceneFloodExtentRecord))
        frame.write.mode("append").saveAsTable(self._flood_extent)
        return record

    def _append_polygons(self, rows: list[FloodPolygonRow]) -> None:
        if not rows:
            return
        frame = self._spark.createDataFrame([asdict(row) for row in rows], ddl_for(FloodPolygonRow))
        polygons = frame.selectExpr(
            "flood_extent_id",
            "scene_id",
            "model_name",
            "model_version",
            "dataset_version",
            "processing_chain_version",
            "polygon_index",
            "ST_GeomFromWKT(wkt, 4326) AS geometry",
            "ST_Area(ST_GeogFromText(wkt)) AS area_m2",
        )
        polygons.write.mode("append").saveAsTable(self._polygons)

    def _flood_area_m2(self, flood_extent_id: str) -> float:
        query = (
            f"SELECT coalesce(sum(area_m2), 0D) AS area FROM {self._polygons} "
            "WHERE flood_extent_id = :flood_extent_id"
        )
        row = self._spark.sql(query, args={"flood_extent_id": flood_extent_id}).first()
        return float(row.area)

    def _summary_view_sql(self, config: FloodExtentConfig) -> str:
        """Each predicted Scene with its Flood extent under the current settings; the flood
        columns are NULL until it is derived. Views take no parameters: the settings are
        validated ints and a code constant, so inlining them is safe."""
        return f"""
CREATE OR REPLACE VIEW {self._summary_view}
COMMENT 'Per Scene and model version: water fraction (Water mask) and flood area (Flood extent)'
AS SELECT
    p.scene_id, p.model_name, p.model_version, p.dataset_version, p.processing_chain_version,
    p.valid_fraction, p.water_fraction,
    f.permanent_water_fraction, f.flood_fraction, f.flood_area_m2, f.n_polygons,
    f.permanent_water_source, f.min_occurrence, f.min_mapping_unit_px, f.flood_extent_id,
    p.water_mask_path, p.predicted_at, f.derived_at
FROM {self._predictions} p
LEFT JOIN (
    SELECT * FROM {self._flood_extent}
    WHERE permanent_water_source = '{GSW_VERSION}'
        AND min_occurrence = {int(config.min_occurrence)}
        AND min_mapping_unit_px = {int(config.min_mapping_unit_px)}
) f USING (scene_id, model_name, model_version)
QUALIFY row_number() OVER (
    PARTITION BY p.scene_id, p.model_name, p.model_version ORDER BY f.derived_at DESC
) = 1
"""


if __name__ == "__main__":
    main()
