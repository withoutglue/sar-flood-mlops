# Day 2 findings – data in, environments ready

Dates: 2026-11-28 – 2026-12-08. Databricks Free Edition (`workspace.sarflood_dev`), CSC Roihu (CPU).

| # | Step | Result | Consequence |
|---|---|---|---|
| 1 | UC Volumes | ✅ Bundle job `setup_storage` creates `raw`, `patches`, `landing`; idempotent | Schema and Volume names live only in `sarflood.storage` (`UcSchema`, `Volume`); names are validated before they reach SQL |
| 2 | Sen1Floods11 v1.1 inspected | ✅ 446 hand-labelled chips; splits train 252 / valid 89 / test 90 / bolivia 15, disjoint. S1 is 2-band VV/VH float32 **dB**, NaN no-data; labels int16 with −1 = no data | No calibration or `log10` on the chip path. −1 must be an ignore index in loss and metrics |
| 4 | Ingest job | ✅ `ingest_sen1floods11`: 2,683 objects / 736.6 MB into `raw/sen1floods11/`, 446 per layer (S1Hand, LabelHand, S1OtsuLabelHand, JRCWaterHand); rerun skips everything | Every file is MD5-checked against the bucket and written atomically |
| 5 | `chips` table | ✅ 446 rows from split CSVs + per-chip STAC items + event metadata; `footprint GEOMETRY(4326)` via `ST_GeomFromWKT` **from a serverless job** | Day 1 open item closed: `st_*` works from jobs. 11 events have chips (Colombia has none); chip prefix `Mekong` = event `Cambodia` |
| 6 | `chip_checks` table | ✅ 445/446 pass. Median valid fraction 0.990. dB range p5 ≥ −45.9, p95 ≤ +0.8 | `Paraguay_34417` (test split) is all NaN → **89 usable test chips**. Ghana is weakest (avg valid 0.66, 8 chips < 10 %) → filter on *patch* valid fraction on Day 3, not chips |
| 7 | `patches` + `dataset_versions` | ✅ Created empty, `delta.appendOnly`, 6 + 4 CHECK constraints; DELETE and an out-of-range INSERT both rejected | Append-only is enforced by Delta. Commit marker: write a version's patches first, its `dataset_versions` row last; readers join on it |
| 8 | Roihu Tykky container | ✅ `/projappl/<project>/sarflood-env`, 1.1 GB, built in `sinteractive`; 14/14 imports + Day 1 network/MLflow check from the container | Versions in `roihu/environment.lock.txt`. Code comes from `PYTHONPATH`, so a `git pull` needs no rebuild. Torch added on Day 5 |
| 9 | Parity scenes | ✅ 4 chips (Ghana, USA, Spain, Sri Lanka; 2 ASC, 2 DESC) traced to 1 GRD product each, all Fast-24h, each fully containing its chip → `configs/parity_scenes.yaml` | Matching on date + relative orbit + orbit direction + footprint is unambiguous once NRT duplicates are dropped |
| 10 | Inference scenes | ✅ 14 scenes from the 10 largest Copernicus EMS flood activations since 2025-11-30 (EMS `max_extent`) → `configs/inference_scenes.yaml` | See caveats below |
| 11 | GRD download (Slurm) | ✅ 4 parity + 14 inference products as SAFE folders on scratch, ≈ 22 GB; all open with xarray-sentinel | Rerunnable; complete files are skipped |

## Gotchas found (all fixed)
- **`.gitignore` `data/` matched `src/sarflood/data/`.** Hatchling left the package out of the wheel and git would not have committed it. Anchored to `/data/`.
- **rasterio 1.5 requires numpy ≥ 2**, which could replace the numpy that serverless preinstalls. Pinned `rasterio==1.4.4` (numpy ≥ 1.24) in `pyproject.toml` and the job environment; pip did not touch numpy.
- **conda-forge's xarray-sentinel 0.9.5 imports `pkg_resources`**, removed from recent setuptools. xarray-sentinel ≥ 0.9.7 and sarsen ≥ 0.9.6 now come from PyPI.
- **Planetary Computer renames SAFE files** (`measurement/iw-vh.tiff`) while `manifest.safe` lists the ESA names. Files are saved under the ESA names.
- **PC's STAC asset list is incomplete for products from the newer ESA processor**: `schema-product-*` points to the RFI annotation and the product annotation is missing. The file list now comes from `manifest.safe`.
- **NRT-3h duplicates** of archive slices exist for the same pass (downlink orbit). Archive slices are preferred.
- **EMS API returns 502 to parallel requests.** Requests are sequential; 5xx are retried with backoff (`sarflood.ingest.http`).
- **Roihu jobs need `source ~/.sarflood.env` in every new login** before `sbatch`; the job stops with a clear message otherwise.

## Inference-scene caveats
- **"Worldwide" is limited by EMS**: only 19 flood activations in 12 months, mostly Europe. Floods EMS did not map (e.g. South Asian monsoon) are absent.
- **Sensor shift**: inference scenes are Sentinel-1A and **1C**; training chips are 1A/1B. Expect it in drift monitoring.
- **7 of 14 are NRT-3h** products (all in Europe) with downlink orbit → the raw-GRD chain must apply precise orbits.
- **5 AOIs lie only partly inside their frame**; inference covers part of those AOIs.

## Open items
- Day 3: decide the patch-level minimum `valid_fraction` from the distribution; record it in `dataset_versions`.
- Day 3: `preprocess_grd.py` must apply precise orbit files (POEORB) for the NRT products.
- Day 5: add torch to the Tykky container (`conda-containerize update`), pinned to the Databricks training/inference versions.
- Roihu PAT from Day 1 expires around 2026-12-28.
- Delete the Day 1 venv on Roihu, and later the Day 1 dummy model and experiment.
