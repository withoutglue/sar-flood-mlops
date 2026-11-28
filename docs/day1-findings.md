# Day 1 findings – platform checks

Date: 2026-11-28. Databricks Free Edition (not LinkedIn-verified), CSC Roihu (CPU).

| # | Check | Result | Consequence |
|---|---|---|---|
| A | Repo + CI | ✅ GitHub Actions: ruff + pytest on Python 3.12 via `uv sync --locked` | Local venv also 3.12 to match Databricks serverless |
| 6 | Personal access tokens | ✅ Created via CLI, used, deleted | Headless auth for Roihu and CI works; no OAuth-only workaround needed |
| 7 | Asset Bundles | ✅ `bundle deploy` + `run`, serverless environment 4 (Python 3.12) | All jobs defined in `databricks.yml` from Day 2 |
| 7 | UC write access | ✅ Job created `workspace.sarflood_dev` | Data lives in `workspace.sarflood_dev` / `workspace.sarflood_prod` |
| 8 | Spatial SQL (warehouse) | ✅ `st_geomfromtext`, `st_geogfromtext`, `GEOMETRY(4326)` column, `st_area` (geodesic m²) | Flood polygons + areas directly in SQL. Still to test: `st_*` from a serverless job |
| 9 | SQL alerts | ✅ Created, TRIGGERED, email delivered | Drift/performance thresholds alert natively |
| 10 | Lakehouse Monitoring | ✅ Works; refresh 4 min 53 s for 500 rows | Too costly as the core drift engine → PSI in `monitor.py`; optional daily monitor on the per-scene summary table |
| 11 | Databricks outbound internet | ✅ All reachable, including the control `example.com` | Databricks jobs can fetch Sen1Floods11 (GCS) and search STAC directly. Not documented for unverified accounts → keep the manual upload path; rerun `net_check` periodically |
| 12 | MLflow from laptop | ✅ Run logged, UC model with (N,2,256,256)→(N,256,256) signature, `@champion` alias, load-by-alias round trip | Registry design confirmed |
| 13 | MLflow from Roihu (Slurm job) | ✅ Run logged, `@champion` loaded and predicted | Roihu can train/log directly; auth via env vars + 30-day PAT |
| 14 | Roihu compute-node internet | ✅ PyPI, PC, GCS, CDSE, Databricks reachable | Downloads run as Slurm batch jobs, never on the login node |

## Open items
- `st_*` functions from a serverless job (`spark.sql`): test when building the inference job.
- Roihu Python env is a plain venv on Lustre (many small files). Move to a Tykky container before real processing jobs.
- Roihu PAT expires after 30 days; same as the access period.
- Dummy model `workspace.sarflood_dev.day1_dummy` and experiment `sarflood-day1` can be deleted once real models exist.
