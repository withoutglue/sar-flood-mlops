# Flood extent findings: Water mask − JRC Permanent water → polygons

Date: 2026-12-12. `batch_inference` job (`bundle run`), all 3 tasks SUCCESS. Champion v1 (Otsu Baseline). Settings: `gsw-1.4-2021`, occurrence ≥ 50, minimum mapping unit 50 px.

**Result:**
- The first `flood_extent` run derived a Flood extent for all 36 Scene predictions:
  - 14 Raw path GRD Scenes
  - 2 Bolivia Chips
  - 20 drift-test Chips: 10 unshifted and 10 `_shift4dB`
- `flood_polygons.geometry` is `GEOMETRY(4326)`, written from the serverless job.
- The geodesic flood area agrees with a pixel-count estimate within 0.7% on every Scene.
- The minimum mapping unit removes most of the predicted flood on several Scenes. Flood area depends strongly on that setting. Ticket 17 calibrated it to 500 px for v1, and the GRD Scenes' total flood area fell by 36% (see below).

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

## Calibrated minimum mapping unit (ticket 17)

Date: 2026-12-12. `calibrate_mmu` job for Champion v1, Dataset version `a431b72e`: 57 val Chips and 89 Test split Chips. Settings: `gsw-1.4-2021`, occurrence ≥ 50.

**What the job does:**
- It runs each whole Chip through the pyfunc and compares the predicted flood with the `LabelHand` flood.
- Both sides lose the same Permanent water.
- Pixels labelled −1, and pixels with no data in the Water mask, are excluded.
- IoU is pooled over Chips.
- The MMU is chosen on val only.

| MMU px | val IoU | val area bias | Test IoU | Test area bias |
|---|---|---|---|---|
| 1 | 0.164 | 4.19 | 0.262 | 2.77 |
| 5 | 0.174 | 3.90 | 0.280 | 2.56 |
| 10 | 0.182 | 3.68 | 0.294 | 2.40 |
| 25 | 0.194 | 3.38 | 0.315 | 2.19 |
| 50 | 0.203 | 3.14 | 0.330 | 2.04 |
| 100 | 0.210 | 2.90 | 0.343 | 1.91 |
| 200 | 0.217 | 2.63 | 0.352 | 1.78 |
| **500** | **0.226** | **2.25** | **0.363** | **1.63** |

Area bias is predicted / reference flood pixels.

**Chosen: 500 px, kept as the production MMU for v1. It is the largest candidate, not an optimum:**
- **IoU still rises at 500 px**, on val and on the Test split. A larger candidate would probably win. But a Chip has 262 144 px and cuts flood regions at its edge, so values above a few hundred px are measured poorly on Chips. The search stops at 500 on purpose.
- **The MMU is correcting the model, not removing speckle.** Area bias is above 2 at every candidate: the Otsu Champion predicts more than twice the labelled flood, and much of the excess is in connected regions. Each larger MMU removes more false alarms than true flood. That is why IoU keeps rising. This is the model's error, and ticket 11 should fix it there.
- **Small floods disappear.** On Ghana_1078550, Ghana_141271, Nigeria_22088 and Nigeria_225131, the Champion predicts water on 6–19% of valid pixels. None of it is in a region of 500 px or more, so their flood area is 0.
- **IoU stays low.** Even at 500 px, val flood IoU is 0.23. The flood areas below are the Otsu Champion's flood areas; read them as an upper estimate, not as a measurement.

**Recalibrate when the Champion changes.** A U-Net Champion should have an area bias near 1, and then its calibration should find a real peak below 500 px.

### Flood area: 50 px → 500 px

`flood_extent` ran after calibration. Its first run found all 36 Scene predictions pending and derived them again at 500 px; a second run found none. The 50 px rows stay in `scene_flood_extent`.

| Scene | 50 px km² | 500 px km² | Change |
|---|---|---|---|
| EMSR851_AOI02 Kelani Ganga | 22.64 | 14.40 | −36% |
| EMSR853_AOI02 Santa Rosa | 564.97 | 420.35 | −26% |
| EMSR856_AOI07 Skadar Lake | 139.33 | 107.82 | −23% |
| EMSR857_AOI01 | 280.93 | 222.96 | −21% |
| EMSR857_AOI06 | 156.30 | 131.23 | −16% |
| EMSR861_AOI05 Coimbra | 224.54 | 113.71 | −49% |
| EMSR861_AOI14 | 388.32 | 216.66 | −44% |
| EMSR864_AOI03 | 32.95 | 23.86 | −28% |
| EMSR865_AOI01 Montería | 486.04 | 245.75 | −49% |
| EMSR866_AOI01 Cognac | 2096.68 | 1461.35 | −30% |
| EMSR866_AOI06 Bordeaux | 932.56 | 398.54 | −57% |
| EMSR868_AOI01 Orestiada | 394.04 | 288.18 | −27% |
| EMSR870_AOI08 Montalvo | 269.64 | 188.97 | −30% |
| EMSR870_AOI11 Machala | 31.21 | 9.39 | −70% |
| **14 GRD Scenes** | **6020.2** | **3843.2** | **−36%** |
| 11 unshifted Chip Scenes | 50.1 | 44.1 | −12% |

**Reading the change:**
- The GRD Scenes lose 16–70% of their flood area.
- The Chips with large connected floods (Bolivia, Mekong_1443339, India_399883) lose about 2%.
- Chips whose predicted water is all small regions drop to 0.
- Flood area moved more between 50 and 500 px than the geodesic area check's 0.7%, by a factor of about 50. The MMU, and behind it the model, is still what decides flood area.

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
  - `flood_calibrations` (append-only) holds one row per model version and calibration run: the chosen MMU, and every candidate's val and Test split IoU and area bias.
  - `scene_summary` view: each Scene's water fraction next to its flood area under its model version's settings, with `mmu_calibrated`.
- **MMU per model version:** the MMU comes from the latest `flood_calibrations` row of the model version with the same GSW version and `min_occurrence`. Without one, `min_mapping_unit_px` in `configs/flood_extent.yaml` is the fallback.
- **Rerun rule:** a change to the settings in `configs/flood_extent.yaml`, or a new calibration of a model version, makes the next run derive the affected Scenes again. Old rows stay.

## Open

- Check the GRD Scenes' flood extent against EMS delineation polygons for the same AOIs. The Chip calibration cannot test MMUs above a few hundred px.
- Recalibrate the MMU when a U-Net Champion is promoted (ticket 11; ticket 10 or 15 can call `calibrate_mmu`).
- An exploratory calibration run (for example, other candidates) also becomes the production MMU, because the latest row wins. A dry-run flag would separate the two.
- The 20 drift-test Chips, including `_shift4dB`, are in `scene_predictions` and now in `scene_summary`. Remove them from `landing/` (and filter them out) if the summary is meant for real Scenes only.
