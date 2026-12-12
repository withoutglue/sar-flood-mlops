"""Bundle job task: Flood extent polygons and flood area for every predicted Scene.

    flood_extent.py CATALOG SCHEMA FLOOD_EXTENT_CONFIG

Runs after batch inference. Each model version's settings are the config, with the minimum
mapping unit (MMU) of its latest `flood_calibrations` row under the same Permanent water
settings, if any (`calibrate_mmu`). For each `scene_predictions` row with no
`scene_flood_extent` row under its model version's settings: read its Water mask, take JRC
GSW Permanent water on the Scene grid (GSW tiles cached in the `raw` Volume), subtract it,
drop flood regions below the MMU and make polygons. Spatial SQL turns them into
`GEOMETRY(4326)` with a geodesic area in `flood_polygons`; then one `scene_flood_extent` row
commits them with the flood area. Scenes predicted before this task existed, and Scenes whose
model version has been calibrated since, are derived on its next run.

A Water mask that cannot be read is skipped; the other Scenes still run, then the task fails
and names the skipped ones, as batch inference does with rejected files.

The `scene_summary` view puts each Scene's flood area under its model version's settings next
to its water fraction.
"""

import argparse
from dataclasses import asdict, fields
from pathlib import Path

import rasterio
from pyspark.sql import SparkSession
from rasterio.errors import RasterioIOError

from sarflood.flood_extent import (
    FLOOD_POLYGONS_TABLE,
    SCENE_FLOOD_EXTENT,
    DerivedSettings,
    FloodExtentConfig,
    FloodPolygonRow,
    MinMappingUnits,
    MmuCalibration,
    SceneFloodExtent,
    SceneFloodExtentRecord,
    derive_flood_extent,
    flood_polygon_rows,
    flood_polygons_create_sql,
    load_flood_extent_config,
    pending_predictions,
    scene_flood_extent_record,
)
from sarflood.infer import SCENE_PREDICTIONS, ScenePredictionRecord
from sarflood.ingest.jrc_gsw import GSW_VERSION, PermanentWaterSource
from sarflood.mmu_calibration import FLOOD_CALIBRATIONS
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

    units = MinMappingUnits.from_calibrations(config, tables.calibrations())
    pending = pending_predictions(tables.predictions(), tables.derived_settings(), units)
    print(
        f"{len(pending)} Scene prediction(s) without Flood extent under their settings "
        f"({GSW_VERSION}, occurrence >= {config.min_occurrence}; min mapping unit "
        f"{config.min_mapping_unit_px} px unless calibrated: {units.describe_calibrated()})"
    )
    raw_volume = uc_schema.volume_path(Volume.RAW)
    gsw = PermanentWaterSource.from_raw_volume(raw_volume, config.min_occurrence)
    derive_pending(pending, FloodExtentDeriver(gsw), tables, units)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("flood_extent_config", type=Path)
    return parser.parse_args()


def derive_pending(
    pending: list[ScenePredictionRecord],
    deriver: "FloodExtentDeriver",
    tables: "FloodTables",
    units: MinMappingUnits,
) -> None:
    """Derive and record each Scene; fail after the last one if any Water mask was unreadable."""
    unreadable = []
    for prediction in pending:
        config = units.config_for(prediction)
        try:
            extent = deriver.derive(prediction, config.min_mapping_unit_px)
        except RasterioIOError as error:
            print(f"SKIPPED {prediction.scene_id} v{prediction.model_version}: {error}")
            unreadable.append(prediction.water_mask_path)
            continue
        record = tables.record(prediction, extent, config)
        print(_report(prediction, record))
    if unreadable:
        raise RuntimeError(f"{len(unreadable)} Water mask(s) could not be read: {unreadable}")


def _report(prediction: ScenePredictionRecord, record: SceneFloodExtentRecord) -> str:
    return (
        f"{record.scene_id} v{record.model_version} (MMU {record.min_mapping_unit_px} px): "
        f"flood area {record.flood_area_m2:.0f} m2, "
        f"{record.n_polygons} polygon(s), water fraction {prediction.water_fraction}, "
        f"permanent {record.permanent_water_fraction}, flood {record.flood_fraction}"
    )


class FloodExtentDeriver:
    """Derives a Scene's Flood extent from its stored Water mask and cached GSW tiles."""

    def __init__(self, gsw: PermanentWaterSource) -> None:
        self._gsw = gsw

    def derive(
        self, prediction: ScenePredictionRecord, min_mapping_unit_px: int
    ) -> SceneFloodExtent:
        with rasterio.open(prediction.water_mask_path) as dataset:
            _require_north_up_lon_lat(dataset)
            water_mask, transform = dataset.read(1), dataset.transform
        permanent = self._gsw.on_grid(transform, water_mask.shape)
        return derive_flood_extent(water_mask, permanent, transform, min_mapping_unit_px)


def _require_north_up_lon_lat(dataset) -> None:
    """GSW is looked up by row and column index, which holds only on a north-up lon/lat grid.
    The Scene contract guarantees it; a Water mask that breaks it must not pass silently."""
    transform = dataset.transform
    if dataset.crs.to_epsg() != EXPECTED_EPSG or transform.b != 0 or transform.d != 0:
        raise ValueError(f"{dataset.name}: not a north-up EPSG:{EXPECTED_EPSG} grid")


class FloodTables:
    """Reads `scene_predictions` and `flood_calibrations`; appends to `flood_polygons` and
    `scene_flood_extent`."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self._predictions = uc_schema.table_full_name(SCENE_PREDICTIONS.name)
        self._flood_extent = uc_schema.table_full_name(SCENE_FLOOD_EXTENT.name)
        self._polygons = uc_schema.table_full_name(FLOOD_POLYGONS_TABLE)
        self._calibrations = uc_schema.table_full_name(FLOOD_CALIBRATIONS.name)
        self._summary_view = uc_schema.table_full_name(SCENE_SUMMARY_VIEW)

    def create_if_missing(self, config: FloodExtentConfig) -> None:
        """The tables, and the summary view for the current settings. `flood_calibrations` is
        created empty if no calibration has run, so it can be read."""
        for table, full_name in (
            (SCENE_FLOOD_EXTENT, self._flood_extent),
            (FLOOD_CALIBRATIONS, self._calibrations),
        ):
            for statement in table.statements(full_name):
                self._spark.sql(statement)
        self._spark.sql(flood_polygons_create_sql(self._polygons))
        self._spark.sql(self._summary_view_sql(config))

    def predictions(self) -> list[ScenePredictionRecord]:
        rows = self._spark.sql(f"SELECT * FROM {self._predictions} ORDER BY predicted_at").collect()
        return [ScenePredictionRecord(**row.asDict()) for row in rows]

    def derived_settings(self) -> set[DerivedSettings]:
        columns = ", ".join(f.name for f in fields(DerivedSettings))
        rows = self._spark.sql(f"SELECT DISTINCT {columns} FROM {self._flood_extent}").collect()
        return {DerivedSettings(**row.asDict()) for row in rows}

    def calibrations(self) -> list[MmuCalibration]:
        columns = ", ".join(f.name for f in fields(MmuCalibration))
        rows = self._spark.sql(f"SELECT {columns} FROM {self._calibrations}").collect()
        return [MmuCalibration(**row.asDict()) for row in rows]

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
        """Each predicted Scene with its Flood extent under its model version's settings: the
        MMU of the latest applicable calibration (as `MinMappingUnits`), else the config's. The
        settings columns show what the Scene is derived under; the flood columns are NULL until
        it is. Views take no parameters: the settings are validated ints and a code constant,
        so inlining them is safe."""
        source, min_occurrence = GSW_VERSION, int(config.min_occurrence)
        return f"""
CREATE OR REPLACE VIEW {self._summary_view}
COMMENT 'Per Scene and model version: water fraction (Water mask) and flood area (Flood extent)'
AS WITH calibrated AS (
    SELECT model_name, model_version, min_mapping_unit_px FROM {self._calibrations}
    WHERE permanent_water_source = '{source}' AND min_occurrence = {min_occurrence}
    QUALIFY row_number() OVER (
        PARTITION BY model_name, model_version ORDER BY calibrated_at DESC
    ) = 1
), settings AS (
    SELECT p.*,
        coalesce(c.min_mapping_unit_px, {int(config.min_mapping_unit_px)}) AS mmu,
        c.min_mapping_unit_px IS NOT NULL AS mmu_calibrated
    FROM {self._predictions} p LEFT JOIN calibrated c USING (model_name, model_version)
)
SELECT
    s.scene_id, s.model_name, s.model_version, s.dataset_version, s.processing_chain_version,
    s.valid_fraction, s.water_fraction,
    f.permanent_water_fraction, f.flood_fraction, f.flood_area_m2, f.n_polygons,
    '{source}' AS permanent_water_source, {min_occurrence} AS min_occurrence,
    s.mmu AS min_mapping_unit_px, s.mmu_calibrated, f.flood_extent_id,
    s.water_mask_path, s.predicted_at, f.derived_at
FROM settings s
LEFT JOIN (
    SELECT * FROM {self._flood_extent}
    WHERE permanent_water_source = '{source}' AND min_occurrence = {min_occurrence}
) f ON f.scene_id = s.scene_id AND f.model_name = s.model_name
    AND f.model_version = s.model_version AND f.min_mapping_unit_px = s.mmu
QUALIFY row_number() OVER (
    PARTITION BY s.scene_id, s.model_name, s.model_version ORDER BY f.derived_at DESC
) = 1
"""


if __name__ == "__main__":
    main()
