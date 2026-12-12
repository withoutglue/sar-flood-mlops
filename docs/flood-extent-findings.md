# Flood extent findings: Water mask − JRC Permanent water → polygons

Date: 2026-12-12. `batch_inference` job (`bundle run`), all 3 tasks SUCCESS. Champion v1 (Otsu Baseline). Settings: `gsw-1.4-2021`, occurrence ≥ 50, minimum mapping unit 50 px.

**Result:**
- The first `flood_extent` run derived a Flood extent for all 36 Scene predictions:
  - 14 Raw path GRD Scenes
  - 2 Bolivia Chips
  - 20 drift-test Chips: 10 unshifted and 10 `_shift4dB`
- `flood_polygons.geometry` is `GEOMETRY(4326)`, written from the serverless job.
- The geodesic flood area agrees with a pixel-count estimate within 0.7% on every Scene.
- The minimum mapping unit removes most of the predicted flood on several Scenes. Flood area depends strongly on that setting.

## Geodesic area check

`flood_km2` is the sum of `ST_Area(ST_GeogFromText(wkt))` over a Scene's polygons. `pixel_estimate_km2` is flood pixels × 100 m² × cos(mean polygon latitude). That is a spherical estimate: Scene pixels are 10 m at the equator on a sphere of the WGS 84 equatorial radius.

| Scene | Latitude | flood km² | estimate km² | Δ |
|---|---|---|---|---|
| EMSR851_AOI02 Kelani Ganga | ~7° N | 22.64 | 22.79 | −0.66% |
| EMSR853_AOI02 Santa Rosa | ~8° N | 564.97 | 568.11 | −0.55% |
| EMSR865_AOI01 Montería | ~9° N | 486.04 | 489.38 | −0.68% |
| EMSR870_AOI08 Montalvo | ~2° S | 269.64 | 271.47 | −0.67% |
| Bolivia_103757 | ~15° S | 4.24 | 4.27 | −0.7% |
| EMSR861_AOI05 Coimbra | ~40° N | 224.54 | 224.78 | −0.11% |
| EMSR866_AOI01 Cognac | ~46° N | 2096.68 | 2098.61 | −0.09% |
| EMSR866_AOI06 Bordeaux | ~45° N | 932.56 | 932.53 | +0.00% |

The difference is systematic. It is about −0.7% near the equator and goes to 0 near 45°. That is the WGS 84 ellipsoid against the sphere: at the equator the meridional radius of curvature is 6 335 km, against 6 378 km for the sphere. So `ST_Area` on GEOGRAPHY is ellipsoidal, in m², and the ring orientation is correct.

The largest Scenes, Cognac (80 288 polygons) and Bordeaux (70 280), span 145–190 km. They show no extra error, so the edge splitting (≤ 100 px per edge) keeps the great-circle arcs on the pixel edges.

## Permanent water

| Scene | Permanent water fraction | Note |
|---|---|---|
| EMSR856_AOI07 Skadar Lake | 0.30 | lake AOI |
| EMSR861_AOI05 Coimbra | 0.18 | coast: sea (GSW 255) |
| EMSR870_AOI11 Machala | 0.14 | coast |
| India_399883 | 0.19 | |
| other GRD Scenes | 0.003–0.05 | inland |

The sea counts as Permanent water, so the coastal Scenes do not report the sea as flood.

## The minimum mapping unit dominates flood area

The flood fraction after dropping regions under 50 px is far below water minus Permanent water on several Scenes:

| Scene | water | permanent | flood | non-permanent water dropped |
|---|---|---|---|---|
| Ghana_1078550 | 0.110 | 0 | 0.003 | 97% |
| Nigeria_225131 | 0.065 | 0 | 0.007 | 89% |
| Coimbra | 0.243 | 0.180 | 0.024 | ≥ 62% |
| Bordeaux | 0.158 | 0.006 | 0.072 | ≥ 52% |
| Cognac | 0.356 | 0.082 | 0.213 | ≥ 22% |
| Orestiada | 0.318 | 0.004 | 0.250 | ≥ 20% |

"≥" is there because permanent pixels predicted dry, such as wind-roughened sea, make water ∩ permanent smaller than permanent.

With the Otsu Champion, much of the Water mask is single-pixel speckle. The filter removes it, which is the intent, but 50 px is not calibrated. A U-Net Champion (ticket 11) will predict much less speckle, so the same setting will remove less. Flood areas from different Champions are therefore not directly comparable, even with the same settings.

## Decisions

- **GSW source:** JRC GSW v1.4 occurrence tiles (10°, 0.00025°). They are downloaded on demand from the public GCS bucket and cached in `raw/jrc_gsw/gsw-1.4-2021/occurrence/`. Tiles are named by their north-west corner.
- **Sea:** sea (255) and tiles GSW does not publish (HTTP 404, all sea) count as Permanent water. Any other HTTP error fails the task.
- **Resampling:** nearest neighbour by index lookup (pixel centre). Both grids are north-up EPSG:4326, so no warp is needed.
- **Small regions:** dropped by GDAL sieve with 4-connectivity, then AND with the input, so small dry holes stay dry.
  - Known gap: a speck of < 50 px inside a small dry hole inside a flood region is kept.
- **Polygons:** made by `rasterio.features.shapes` as WKT. Spatial SQL turns them into `GEOMETRY(4326)` (`ST_GeomFromWKT`) with a geodesic area (`ST_Area(ST_GeogFromText)`).
- **Tables and view:**
  - `scene_flood_extent` (append-only) holds one row per Scene, model version and settings, and commits that Scene's polygons by `flood_extent_id`.
  - `flood_polygons` (append-only) holds the polygons. A polygon counts only if its `flood_extent_id` is in `scene_flood_extent`.
  - `scene_summary` view: each Scene's water fraction next to its flood area under the current settings.
- **Rerun rule:** a change to the settings in `configs/flood_extent.yaml` makes the next run derive every Scene again. Old rows stay.

## Open

- Calibrate `min_mapping_unit_px`, for example against EMS delineation polygons for the same AOIs, or at least report flood area at a few values.
- The 20 drift-test Chips, including `_shift4dB`, are in `scene_predictions` and now in `scene_summary`. Remove them from `landing/` (and filter them out) if the summary is meant for real Scenes only.
