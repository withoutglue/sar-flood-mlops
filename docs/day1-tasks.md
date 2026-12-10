# Day 1 – Tasks

Repo: `/Users/simoliimatta/devops-with-docker/cc_research/databricks-mlops/sar-flood-mlops/`

Status: ☐ todo · ☑ done · ⚠ done with fallback

## A. Repo + CI skeleton
- ☑ 1. Create the repo: `git init`, `.gitignore`, `pyproject.toml`, and the `src/sarflood/` layout from plan §4.2 with empty modules
- ☑ 2. Lint and tests: ruff + pytest, plus one trivial test
- ☑ 3. GitHub Actions workflow: lint + tests on every push
- ☑ 4. Create the GitHub remote and push; check that the first CI run is green

## B. Databricks access
- ☑ 5. Install the Databricks CLI and log in to the Free Edition workspace (OAuth profile `free`, user is workspace admin; managed catalogs: `workspace`, `main`)
- ☑ 6. PAT check: **PATs work on Free Edition** (created via CLI, verified, deleted). No fallback needed. Data location: `workspace.sarflood_dev` / `workspace.sarflood_prod`

## C. Databricks feature checks (record pass or fallback for each)
- ☑ 7. Asset Bundles: deploy a minimal `databricks.yml` with one hello-world job. **Works** (serverless env 4; job created `workspace.sarflood_dev`)
- ☑ 8. Spatial SQL on the SQL warehouse: **works**. `st_geomfromtext`, `st_geogfromtext` (geodesic area in m²), `GEOMETRY(4326)` Delta column, `st_astext`, `st_srid` all OK. (Not yet tested from a serverless job; check in the inference job.)
- ☑ 9. SQL alerts: **work**. Created, reached TRIGGERED, email delivered
- ☑ 10. Lakehouse Monitoring: **works** (time-series monitor, profile + drift tables + dashboard). Refresh took 4 min 53 s for 500 rows → use sparingly (daily at most). Decision: core drift (PSI on histograms) stays in `monitor.py`; optional monitor on the per-scene summary table as a bonus
- ☑ 11. Outbound internet (bundle job `net_check`): **all reachable**: PyPI, PC STAC + blob, GCS Sen1Floods11, CDSE STAC, AWS S3 us-west-2, GitHub, and the control example.com. Outbound is effectively open (account is **not** LinkedIn-verified, so this is the default state and less documented than reality; could be tightened without notice). Rerun `net_check` periodically, since the policy may change

## D. MLflow end to end
- ☑ 12. From the laptop: log a dummy run to Databricks MLflow, register a dummy model in UC with a signature, set an alias. **Works**: `workspace.sarflood_dev.day1_dummy` v1 @champion, (2,2,256,256)→(2,256,256) signature, load-by-alias round trip OK (`scripts/day1_mlflow_check.py`)

## E. Roihu
- ☑ 13. MLflow logging from Roihu, run from inside a Slurm job only (login-node run dropped: no decision depends on it). **Works**: run logged, `@champion` loaded and predicted (`scripts/roihu_check.py`, `slurm/roihu_check.sh`). Auth via `DATABRICKS_HOST`/`DATABRICKS_TOKEN` in `~/.sarflood.env` (chmod 600), 30-day PAT
- ☑ 14. Compute-node internet: **open**: PyPI, Planetary Computer, GCS, CDSE and the Databricks host all reachable from a Slurm job → downloads run as batch jobs

## F. Wrap-up
- ☑ 15. Record the results in `docs/day1-findings.md`; update plan §2 with any fallbacks

## Needs the user
- Databricks login (browser)
- GitHub repo creation, if `gh` isn't authenticated
- Roihu SSH access and project number
