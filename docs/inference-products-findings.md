# Inference Products findings: Raw path → `landing/` → batch inference and drift

Date: 2026-12-11. Processing chain `raw-path-1+sarsen-0.9.6+xarray-sentinel-0.9.7`, Champion v1 (Otsu Baseline, Dataset version v1).

**Result:**
- All 14 inference Products became Scenes. Each one was uploaded to `landing/`, predicted and measured for drift.
- No Scene raised a drift warning.
- **No Sentinel-1C shift is visible.** The mean per-Scene PSI of the S1C Scenes is *lower* than that of the S1A Scenes. Per-Scene PSI follows what a Scene contains, not which platform took it.

## Raw path on Roihu

Slurm array job 3892135 (`slurm/inference_products.sh`, 8 CPUs, 96G requested). All 14 tasks `COMPLETED`. The run report lists `14 processed, 0 failed, 0 missing of 14`.

Each Scene covers its EMS AOI box cut to the Product's GCP footprint.

### Precise orbits
Every Product, including the 7 NRT-3h Products that have only a downlink orbit, used a POEORB from ESA STEP:
- the platform matches the Product's;
- the validity window (22:59:42 the day before to 00:59:42 the day after) covers the acquisition;
- the file was generated about 20 days after the acquisition.

| NRT-3h Scene | POEORB |
|---|---|
| EMSR861_AOI14 Sevilla | `S1C_OPER_AUX_POEORB_OPOD_20260217T070826_V20260127T225942_20260129T005942` |
| EMSR861_AOI05 Coimbra | `S1C_OPER_AUX_POEORB_OPOD_20260221T070836_V20260131T225942_20260202T005942` |
| EMSR866_AOI06 Bordeaux | `S1A_OPER_AUX_POEORB_OPOD_20260309T070424_V20260216T225942_20260218T005942` |
| EMSR866_AOI01 Cognac | `S1C_OPER_AUX_POEORB_OPOD_20260315T070831_V20260222T225942_20260224T005942` |
| EMSR864_AOI03 Salvaterra de Magos | `S1C_OPER_AUX_POEORB_OPOD_20260227T070857_V20260206T225942_20260208T005942` |
| EMSR856_AOI07 Skadar Lake | `S1A_OPER_AUX_POEORB_OPOD_20260130T070430_V20260109T225942_20260111T005942` |
| EMSR868_AOI01 Orestiada | `S1C_OPER_AUX_POEORB_OPOD_20260311T070832_V20260218T225942_20260220T005942` |

### Runtime and memory per Product
The script measures its own run (14–605 s, peak 13.0–93.9 GiB). Slurm's MaxRSS below is 0.4–1.5 GiB higher.

| # | Scene (AOI) | Platform | Timeliness | Scene px | Mpx (AOI box) | Elapsed | MaxRSS GiB | GiB/Mpx |
|---|---|---|---|---|---|---|---|---|
| 0 | EMSR857_AOI06 Palmeira | S1C | Fast-24h | 12572×5665 | 71 (108) | 3:27 | 43.7 | 0.61 |
| 1 | EMSR857_AOI01 Chibabel | S1A | Fast-24h | 9003×10260 | 92 (92) | 5:37 | 77.5 | 0.84 |
| 2 | EMSR861_AOI14 Sevilla | S1C | NRT-3h | 9204×13378 | 123 (171) | 5:53 | 58.9 | 0.48 |
| 3 | EMSR861_AOI05 Coimbra | S1C | NRT-3h | 9495×17106 | 162 (270) | 8:16 | 71.9 | 0.44 |
| 4 | EMSR866_AOI06 Bordeaux | S1A | NRT-3h | 9570×18906 | 181 (181) | 10:11 | **94.5** | 0.52 |
| 5 | EMSR866_AOI01 Cognac | S1C | NRT-3h | 9755×14488 | 141 (141) | 10:05 | 79.3 | 0.56 |
| 6 | EMSR864_AOI03 Salvaterra de Magos | S1C | NRT-3h | 1752×13229 | 23 (126) | 1:43 | 19.4 | 0.84 |
| 7 | EMSR865_AOI01 Monterìa | S1C | Fast-24h | 15920×7064 | 112 (112) | 5:52 | 78.7 | 0.70 |
| 8 | EMSR856_AOI07 Skadar Lake | S1A | NRT-3h | 3330×5139 | 17 (17) | 0:56 | 19.1 | 1.12 |
| 9 | EMSR868_AOI01 Orestiada | S1C | NRT-3h | 4788×4398 | 21 (21) | 1:02 | 27.1 | 1.29 |
| 10 | EMSR853_AOI02 Santa Rosa del Sara | S1C | Fast-24h | 12671×13096 | 166 (182) | 8:21 | 78.6 | 0.47 |
| 11 | EMSR851_AOI02 Kelani Ganga River | S1C | Fast-24h | 1272×3803 | 5 (5) | 0:26 | 16.3 | 3.37 |
| 12 | EMSR870_AOI08 Montalvo | S1A | Fast-24h | 3793×5581 | 21 (21) | 0:56 | 29.4 | 1.39 |
| 13 | EMSR870_AOI11 Machala | S1A | Fast-24h | 2536×3601 | 9 (9) | 0:33 | 13.9 | 1.52 |

### Cutting the AOI box to the footprint
The cut made 5 Scenes smaller:
- Coimbra: 270 → 162 Mpx
- Salvaterra de Magos: 126 → 23 Mpx
- Palmeira: 108 → 71 Mpx
- Sevilla: 171 → 123 Mpx
- Santa Rosa: 182 → 166 Mpx

The swath is tilted, so the corners of these Scenes are still no data. Their valid fraction is 0.43–0.89. Salvaterra's Product covers only a sliver of its AOI: valid fraction 0.43.

### Memory: the largest Scene almost hit the limit
Bordeaux peaked at 94.5 GiB of the 96 GiB requested. Memory grows at about 0.45–0.55 GiB per Mpx above a floor of about 14 GiB. At that rate, 96G holds Scenes up to about 180 Mpx, and any larger AOI will run out of memory.

Two fixes:
- request more memory per task;
- make the Raw path's memory use scale less with Scene size. Ticket 06 showed that the DEM step and sarsen geocoding hold whole-grid float64 arrays.

### Runtime
At most 10 min per Product. About 63 min of task time in total, run in parallel.

## Upload and batch inference

- `slurm/upload_scenes.sh`: `14 uploaded, 0 skipped, 0 conflicts`. A second run printed `0 uploaded, 14 skipped, 0 conflicts`, so the upload is safe to rerun.
- `batch_inference` with Champion v1: one `scene_predictions` row and one Water mask under `predictions/water_mask/v1/` for each of the 14 Scenes. Every row carries `processing_chain_version` `raw-path-1+sarsen-0.9.6+xarray-sentinel-0.9.7`.
- The windowed reads handled the 181-Mpx Bordeaux Scene on serverless.
- Water fractions are 0.047–0.445, all inside the prediction drift bounds (0.001–0.5). Skadar Lake, a lake AOI, is highest at 0.445.

## Drift

`monitor_drift` wrote a `scene_drift` row for all 14 Scenes.

The latest Drift window holds 5 Scenes: EMSR866 ×2, EMSR868 and EMSR870 ×2. Its pooled PSI is VV 0.033 and VH 0.038, against a threshold of 0.722, so there is no warning. The pooled value is much lower than most of the per-Scene values (0.04–1.32), as ADR 0002 expects: pooling averages content out, and the two large Bordeaux-area Scenes dominate the pool.

### Per-Scene PSI by platform (model v1, synthetic shifts excluded)

| Platform | Scenes | mean PSI VV | mean PSI VH |
|---|---|---|---|
| Sen1Floods11 Chips | 11 | 0.57 | 0.56 |
| S1A (Raw path) | 5 | 0.55 | 0.52 |
| S1C (Raw path) | 9 | 0.24 | 0.33 |

### The Sentinel-1C shift: not visible
- The S1C Scenes sit *closer* to the Drift reference than both the S1A Scenes and the Chips.
- The S1A mean comes from two Scenes with unusual content:
  - Machala (coastal, PSI VV 1.32)
  - Skadar Lake (lake, 0.85)

  The other three S1A Scenes are at 0.05–0.38.
- Two Activations have both platforms:
  - EMSR857: S1A 0.14 / 0.35, S1C 0.41 / 0.93 (VV / VH)
  - EMSR866: S1A 0.05 / 0.07, S1C 0.15 / 0.21

  In both, S1C is higher. But the AOIs and dates differ, so this is two observations of content, not a platform effect.

**Conclusion.** With 5 S1A and 9 S1C Scenes over different ground, per-Scene PSI cannot separate the platform from content. The data show no S1C shift, and nothing large enough to raise input drift. The dashboard's platform chart ("Sensor shift: mean per-Scene PSI by platform") renders this comparison, but it does not show a shift.

A real test of the platform needs the same ground seen by both platforms, e.g. the same relative orbit and AOI, one S1A and one S1C pass a few days apart with no flood change.
