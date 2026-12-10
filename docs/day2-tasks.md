# Day 2 – Tasks

Repo: `/Users/simoliimatta/devops-with-docker/cc_research/databricks-mlops/sar-flood-mlops/`
Plan Day 2: Sen1Floods11 → Volume via a bundle job; scene metadata + patch index Delta tables; Roihu container env; GRD download for parity + inference scenes.

Status: ☐ todo · ☑ done · ⚠ done with fallback

## A. Storage
- ☑ 1. (bundle job `setup_storage`, idempotent; bracketed-paste artifact fixed; order is now ruff → validate → deploy → run) Create UC Volumes in `workspace.sarflood_dev`: `raw` (source data), `patches` (Day 3 tiles), `landing` (inference input)

## B. Sen1Floods11 ingestion
- ☑ 2. Inspect `gs://sen1floods11` v1.1: layout, sizes, which metadata exists. Findings:
  - HandLabeled: `S1Hand` 446 files / 730 MB · `LabelHand` 446 / 2.6 MB · `S1OtsuLabelHand` 446 / 1.7 MB · `JRCWaterHand` 446 / 0.5 MB · `S2Hand` 446 / 1.0 GB. WeaklyLabeled 33 GB, perm_water 1.5 GB, checkpoints 0.5 GB
  - Splits (`splits/flood_handlabeled/`): train 252, valid 89, test 90, bolivia 15 = 446, disjoint. Bolivia is in none of the other three
  - `Sen1Floods11_Metadata.geojson`: **12 events** with `s1_date`, `orbit`, `rel_orbit_num`, `VH_thresh`. No S1 scene ID → parity scenes found by date + relative orbit + footprint
  - Per-chip STAC item (`catalog/sen1floods11_hand_labeled_source/<id>/<id>.json`): country, chip_id, datetime, footprint polygon
  - `S1Hand`: 2 bands **VV, VH**, float32, **already dB**, EPSG:4326, 512×512, ~8.98e-5° (10 m), **no-data = NaN**. The sample Bolivia chip is 61% NaN → per-chip valid fraction matters
  - `LabelHand`: int16, **−1 = no data**, 0 = dry, 1 = water → −1 must be an ignore index in the loss and metrics
  - **Subset fetched:** S1Hand + LabelHand + S1OtsuLabelHand (reference Otsu labels) + JRCWaterHand (permanent water, for flood = water − permanent) + splits + metadata + hand-labelled catalog ≈ 735 MB. Skip S2Hand, WeaklyLabeled, perm_water, checkpoints
- ☑ 3. (12 tests pass; real-bucket listing: 2,683 objects, 736.6 MB, counts OK) `src/sarflood/ingest/sen1floods11.py`: list + filter + download logic, with unit tests written first (pure listing/filter functions, no network in tests)
- ☑ 4. (446 per layer for all 4 layers; rerun skipped everything; `UcSchema`/`Volume` in `sarflood.storage`; wheel has no Requires-Dist) Bundle job `ingest_sen1floods11` → `/Volumes/workspace/sarflood_dev/raw/sen1floods11/`; run it; verify counts (expect 446 S1 chips + 446 label masks)

## C. Delta tables
- ☑ 5. (job `build_chips_table`: 446 rows, `CREATE OR REPLACE` from a temp view, `ST_GeomFromWKT(…, 4326)` works from a serverless job; `sarflood.data.chip_catalog` with 15 tests. **Gotcha:** `.gitignore` `data/` matched `src/sarflood/data/`, so hatchling left it out of the wheel → anchored it to `/data/`) `chips` table: chip_id, event/country, S1 acquisition date, footprint (`GEOMETRY(4326)`), official split, Bolivia flag, S1 + label paths
  - Pre-checks (curl): the hand-labelled chips cover **11 events**. Colombia is in the metadata but has no hand-labelled chips
  - The chip prefix `Mekong` corresponds to metadata `location: Cambodia`, so the mapping needs an explicit alias
  - STAC `datetime` equals `s1_date` (checked on Somalia, where s1 and s2 dates differ)
  - Counts per prefix: Bolivia 15, Ghana 53, India 68, Mekong 30, Nigeria 18, Pakistan 28, Paraguay 67, Somalia 26, Spain 30, Sri-Lanka 42, USA 69
- ☑ 6. (job `check_chips`, rasterio 1.4.4 pinned so serverless numpy is left alone, and pip did not reinstall it. **445/446 pass**; median valid_fraction 0.990. The only failure is `Paraguay_34417` (test split): all-NaN S1, so it correctly fails `db_range` and has valid_fraction 0. dB range observed: p5 ≥ −45.9, p95 ≤ +0.8, well inside [−50, +10]. Ghana is the weakest: avg valid 0.66, 8 chips under 10% valid) Data checks on every chip: label exists, EPSG:4326, 512×512, 2 bands, dB value range sane, no-data fraction. Results in a `chip_checks` table
- ☑ 7. (job `create_patch_tables`, safe to rerun: `patches` with 6 CHECK constraints and `dataset_versions` with 4, both `delta.appendOnly`. DELETE was rejected, and an INSERT with valid_fraction 1.5 was rejected. Commit-marker rule: write the version row last, and readers join on it) `patches` table schema (empty; filled Day 3), including `dataset_version`, append-only

## D. Roihu
- ☑ 8. (Tykky in `/projappl/<project>/sarflood-env`, 1.1 GB; built in `sinteractive`. `slurm/env_check.sh`: 14/14 OK plus the Day 1 network/MLflow check from the container; versions in `roihu/environment.lock.txt`. 1st build: xarray-sentinel/sarsen failed with `No module named 'pkg_resources'`. conda-forge's xarray-sentinel 0.9.5 uses it, and recent setuptools removed it → both now come from PyPI: xarray-sentinel ≥ 0.9.7, sarsen ≥ 0.9.6) Tykky container env (Python 3.12 + mlflow, rasterio, sarsen, …) replacing the Day 1 venv
- ☑ 9. (`configs/parity_scenes.yaml` via `scripts/find_parity_scenes.py` and `sarflood.ingest.scene_search`, 13 tests. 4 chips, 1 product each, all Fast-24h, each fully containing its chip: Ghana_141910 (S1B, ASC 147), USA_86502 (S1A, ASC 136), Spain_3285448 (S1A, DESC 110), Sri-Lanka_713926 (S1B, DESC 19). Spain also had an NRT-3h duplicate with downlink orbit → rule: prefer archive slices) Parity scenes: pick 3–5 chips; find each chip's source S1 GRD scene (ID/date/orbit) on Planetary Computer or CDSE
- ☑ 10. (**14 scenes** from the 10 largest Copernicus EMS flood activations since 2025-11-30, ranked by EMS `max_extent`, up to 2 largest AOIs each. The first IW VV+VH acquisition ≤ 12 days after the event, via `sarflood.ingest.ems` + `scene_search.find_first_scene_after` + `scripts/find_inference_scenes.py`. Notes: EMS is Europe-heavy (only 19 flood activations in 12 months); scenes are S1A/S1C (training is S1A/S1B → sensor shift for monitoring); 7 of 14 are NRT-3h with downlink orbit, all in Europe; 5 AOIs only partly inside their frame; Bolivia AOI08 had no scene in the window) Inference scene list `configs/inference_scenes.yaml`: 10–20 scenes over flood events outside Sen1Floods11, recent floods worldwide
- ☑ 11. (`slurm/download_grd.sh` + `sarflood.ingest.grd_download`: 4 parity + 14 inference products in `$SARFLOOD_GRD_DIR/{parity,inference}`, ≈ 22 GB, confirmed on Roihu. 1st run: all 4 parity products opened with xarray-sentinel, but the inference products lacked the main product annotation. For products from the newer ESA processor, PC's STAC assets `schema-product-*` point to the RFI annotation instead → the file list now comes from `manifest.safe` (measurement/ + annotation/), and each file is saved under its ESA name. Also fixed: the xarray-sentinel check stopped at the first failure. Gotcha: `source ~/.sarflood.env` before `sbatch` in every new login) Slurm download job: parity + inference GRD scenes → `/scratch/<project>/sarflood/grd/`

## E. Wrap-up
- ☑ 12. (`docs/day2-findings.md` written; `sar-mlops-plan.md` updated: data sources, raw-GRD orbits, Day 2/3 rows, risks; commit by the user) Record the results in `docs/day2-findings.md`; tick tasks; commit

## Risks for today
- Step 9: Sen1Floods11 metadata may not hold S1 scene IDs, only dates and footprints → match on footprint + date + orbit via STAC search.
- Step 10 blocks step 11 for the inference part; parity downloads can start without it.
- Probably more than a day of work: steps 8–11 can slip into Day 3 without blocking the Databricks side.
