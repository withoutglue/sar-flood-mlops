# sar-flood-mlops

An MLOps pipeline that maps surface water in Sentinel-1 SAR images and derives flood extent from it. It runs on Databricks Free Edition. The model is small on purpose: the project is about the pipeline. That covers versioned data, tracked experiments, a registry with a statistical promotion gate, scheduled batch inference, drift and performance monitoring, and retraining.

Terms in **bold** have a fixed meaning, defined in [GLOSSARY.md](GLOSSARY.md). For a plain-language walk through every stage, see [docs/pipeline-explained.md](docs/pipeline-explained.md).

## Architecture

```mermaid
flowchart LR
    subgraph SRC["Public sources"]
        GCS[gs://sen1floods11<br/>hand-labelled Chips]
        PC[Planetary Computer<br/>Sentinel-1 GRD Products]
        JRC[JRC Global Surface Water]
    end

    subgraph OFF["Off-platform: laptop or Roihu (Slurm)"]
        RAW[Raw path<br/>scripts/run_raw_path.py]
        SWEEP[Ablation sweep<br/>slurm/ablation_sweep.sh]
    end

    subgraph DBX["Databricks Free Edition: bundle jobs, serverless CPU"]
        direction TB
        VOL[(UC Volumes<br/>raw, patches, landing, predictions)]
        DS[ingest, chips, build_dataset_version<br/>append-only Dataset versions]
        TRAIN[train_baseline, train_unet]
        REG[(UC registry<br/>@champion, @challenger, @previous_champion)]
        GATE[evaluation_gate]
        INF[batch_inference, daily 06:00 UTC<br/>then flood_extent, monitor_drift, check_retrain]
        MON[(scene_predictions, scene_flood_extent,<br/>scene_drift, drift_windows)]
        LB[label_batch<br/>release, score, check_retrain]
        RR[(retrain_requests)]
        RT[retraining<br/>fine-tune, gate, close requests]
        DASH[Dashboard + SQL alerts]
        RB[rollback]
    end

    GCS --> VOL --> DS --> TRAIN --> REG
    PC --> RAW -- "Scene upload" --> VOL
    SWEEP -- "MLflow runs" --> REG
    REG --> GATE --> REG
    VOL --> INF
    REG --> INF
    JRC --> INF
    INF --> MON --> DASH
    MON --> RR
    LB --> RR --> RT --> GATE
    RB --> REG
    RB --> INF
```

Code and CI live on GitHub. CI runs ruff and pytest. The jobs, dashboard and alerts are deployed with a Databricks Asset Bundle ([databricks.yml](databricks.yml)).

## Data flow

1. **Training data.** `ingest_sen1floods11` copies the hand-labelled Sen1Floods11 **Chips** from the public bucket into the `raw` Volume. `build_chips_table` and `check_chips` index and check them. `build_dataset_version` runs the **Chip path**, cuts **Patches** and appends them to the `patches` table with a new `dataset_versions` row. A **Dataset version** is a hash of the sorted Patch manifest plus the Chip path config, and rows are never overwritten. The splits are by **Event**. The **Bolivia set** and the **Label stream** (Mekong, Somalia) are held out of train and val.
2. **Training.** `train_baseline` logs the Otsu **Baseline**, and the first one becomes the **Champion**. `train_unet` trains a compact U-Net and registers it as **Challenger**. Off-platform runs (Roihu, laptop) log to the same MLflow experiment with the same code. Every model is an MLflow pyfunc that bundles the Chip path and its config, and it is logged with its Dataset version and **Drift reference**.
3. **Evaluation gate.** `evaluation_gate` scores the Challenger and the Champion per Chip on the Bolivia set and the **Test split**. It runs a paired bootstrap (1,000 resamples) on the IoU difference. It promotes only when the lower 95% bound is above the margin on both, and when the Challenger also beats the Baseline. `@champion` then moves to `@previous_champion`. The thresholds are in [configs/gate.yaml](configs/gate.yaml); they were fixed before the first gate run.
4. **Scenes.** The **Raw path** turns a GRD **Product** into a **Scene**: a sigma0-dB GeoTIFF (VV, VH) in EPSG:4326 at 10 m, the same form as the Chips. It runs off-platform (laptop or Roihu) and the Scene is uploaded to the `landing` Volume. The **Parity check** compares the Raw path with the GEE Chips. It passed: the median |Δ| is below 1 dB in both polarisations for all 4 parity Chips ([docs/parity-findings.md](docs/parity-findings.md)).
5. **Batch inference** (daily). `batch_inference` predicts every Scene in `landing/` that the current Champion has not predicted. It cuts the Scene into **Tiles** and writes the **Water mask** to the `predictions` Volume and one `scene_predictions` row. A file that breaks the inference input contract is not predicted, and the run fails naming it. `flood_extent` subtracts JRC **Permanent water** from the Water mask and removes regions below the minimum mapping unit. It writes polygons (`GEOMETRY(4326)`) and a `scene_flood_extent` row. Every output row records `model_version`, `dataset_version` and `processing_chain_version`.
6. **Monitoring.** `monitor_drift` writes the input drift (PSI of Chip-path histograms against the Drift reference) and the prediction drift (water fraction) per Scene to `scene_drift`. It also writes one row per **Drift window** to `drift_windows`. `check_retrain` writes a **Retrain request** when a Drift window warns or the retrain interval has passed. Two SQL alerts and the `sarflood monitoring` dashboard read these tables.
7. **Performance.** `label_batch` releases one **Label batch** of the Label stream. It scores the Champion on it (`label_batch_performance`) and runs `check_retrain`. That writes a Retrain request for a new Label batch, or for an IoU drop of more than 0.05 against the Champion's val IoU.
8. **Retraining.** `retraining` takes every open Retrain request. It writes a Dataset version with the requested Label batches in train, fine-tunes the **Warm start** on it, registers the result as Challenger, runs the gate and closes the requests. It runs on Databricks serverless CPU and needs nothing from Roihu.
9. **Rollback.** `rollback` makes the **Previous champion** the Champion again. It then re-predicts every Scene the rolled-back version predicted and reruns Flood extent and monitoring for them.

## Design decisions

- **The model predicts all water; flood extent is derived** ([ADR 0001](docs/adr/0001-model-predicts-water-not-flood.md)). Permanent water and flood water look the same in one SAR image. Prediction drift is measured on the Water mask, so a change in the JRC layer cannot raise a model alert.
- **Input drift alerts on a Drift window, not on one Scene** ([ADR 0002](docs/adr/0002-input-drift-alerts-on-pooled-scenes.md)). One Scene's histogram mostly shows its content. Pooling 5 Scenes makes a radiometric shift visible. The window size and the PSI threshold (0.722) were calibrated on held-out Chips against a +4 dB shift.
- **The inference input contract keeps the pipeline independent of Roihu.** Batch inference accepts only Scenes in `landing/`. Where a Scene was made is not part of the contract. Roihu was used for the 14 inference Products and the Ablation sweep. A laptop runs the same entrypoints, only more slowly (see [Raw path on a laptop](#raw-path-on-a-laptop)).
- **One SAR processing chain for training and inference.** The Raw path imitates the GEE processing behind the Chips, and the Parity check proves it. The Chip path is bundled inside every pyfunc. The **Pyfunc consistency test** in CI checks that it gives the same tensors as the standalone Chip path.
- **Dataset versions are append-only rows, not Delta time travel.** Predictive optimisation VACUUMs Unity Catalog managed tables after 7 days, so time travel cannot hold a version. Each run logs its Dataset version and the manifest as an MLflow artifact.
- **A statistical gate, with the Baseline as the floor.** The gate uses a per-Chip paired bootstrap on the Bolivia set and the Test split. With 15 Bolivia Chips the gate has little power, so "not promoted" means "no evidence of improvement" (see [Known limitations](#known-limitations)).
- **Batch jobs, not serving endpoints.** Free Edition has no GPU or custom-model serving, so inference is a scheduled CPU job. Scenes are cut into Tiles and read in row strips, so a 270-Mpx Scene fits in memory.
- **Lineage on every output row.** `model_version`, `dataset_version` and `processing_chain_version` tell a rollback which outputs to recompute.
- **One workspace, two targets.** `dev` (`workspace.sarflood_dev`) holds the data and the Champion, and its daily schedule is unpaused. `prod` (`workspace.sarflood_prod`) is defined but not bootstrapped.

## How to run

### Setup

```bash
uv sync                       # Python 3.12: dev, ml and train groups
uv run ruff check . && uv run pytest
databricks bundle validate
databricks bundle deploy      # dev target: builds the wheel, deploys jobs, dashboard, alerts
```

The Databricks CLI uses the default profile in `~/.databrickscfg`. Scripts that log to MLflow from outside Databricks need `DATABRICKS_HOST` and `DATABRICKS_TOKEN`.

### Bootstrap a target (once, in order)

```bash
databricks bundle run setup_storage          # schema + Volumes
databricks bundle run ingest_sen1floods11    # Chips -> raw Volume
databricks bundle run build_chips_table
databricks bundle run check_chips
databricks bundle run create_patch_tables
databricks bundle run build_dataset_version  # Dataset version v1 + manifest
databricks bundle run train_baseline         # Otsu Baseline -> @champion
databricks bundle run calibrate_psi          # Drift window size and PSI threshold (configs/monitoring.yaml)
databricks bundle run calibrate_mmu          # minimum mapping unit for the Champion
```

### Models

| Job | What it does |
|---|---|
| `train_unet` | Train a U-Net ([configs/unet.yaml](configs/unet.yaml)) → `@challenger` → gate |
| `evaluation_gate` | Gate the current `@challenger` |
| `sweep_select_and_gate` | After the Ablation sweep: best Sweep variant on val → `@challenger` → gate |
| `register_dummy_challenger` | A deliberately weak Challenger, to check that the gate refuses it |
| `rollback` | `@previous_champion` → `@champion`, then re-predict the affected Scenes. Never while `batch_inference` runs |

### Inference, monitoring, retraining

| Job | When |
|---|---|
| `batch_inference` | Daily at 06:00 UTC: predict new Scenes, then `flood_extent`, `monitor_drift`, `check_retrain` |
| `label_batch --params batch_number=N` | By hand: release Label batch N, score the Champion, check thresholds |
| `retraining` | By hand (`--no-wait`, it is long): answer every open Retrain request |

SQL alerts `sarflood input drift` and `sarflood prediction drift` run daily at 07:00 UTC. A failed task in a multi-task job resumes with `databricks jobs repair-run`; the tasks skip work that is already done.

### Raw path on a laptop

```bash
uv sync --group raw          # sarsen, xarray-sentinel, rioxarray, dask, planetary-computer
uv run --group raw python scripts/download_grd.py --dest ~/sarflood/grd --product <product ID>
PROJ_NETWORK=ON uv run --group raw python scripts/run_raw_path.py \
    --safe ~/sarflood/grd/<product ID>_*.SAFE --bbox W S E N --out ~/sarflood/scenes/<name>.tif
databricks fs cp ~/sarflood/scenes/<name>.tif dbfs:/Volumes/workspace/sarflood_dev/landing/
```

`run_raw_path.py` fetches the precise orbit (ESA STEP), the NASADEM tiles and the EGM96 geoid. The download adds Planetary Computer's 4-character suffix to the SAFE folder name; the glob matches it. It reads the Scene back through the inference input contract before it exits. The DEM it writes goes to a `dem/` subfolder: upload only the Scene. Memory grows with the box, so keep it a few tenths of a degree on a 16 GB laptop. The next daily run predicts the Scene with no further step.

### Roihu (Slurm)

The Roihu container, GRD downloads, Parity check, the 14 inference Products and the Ablation sweep are described in [roihu/README.md](roihu/README.md). The job scripts are in [slurm/](slurm/).

## Repository layout

```
configs/      gate, monitoring, flood extent, dataset, U-Net, fine-tune, sweep, Product lists
dashboards/   the monitoring dashboard (Lakeview JSON)
docs/         plan, findings per stage, ADRs
jobs/         Databricks job entrypoints (thin: argument parsing, Spark, MLflow)
roihu/        Roihu container definition and runbook
scripts/      off-platform entrypoints: Product search and download, Raw path, upload, parity
slurm/        Roihu batch scripts
src/sarflood/ the library: Chip path, Raw path, models, gate, inference, monitoring, retraining
tests/        pytest, including the Pyfunc consistency test and smoke training
```

## Known limitations

**Fine-tuning does not improve the model.** The retraining job fine-tunes the warm start (the Champion if it is a U-Net, otherwise U-Net v3) on train Patches plus the released Label batches. In every run so far, val IoU at every fine-tuning epoch was lower than the warm start's own: 0.034 to 0.064 lower, from a warm start at 0.66. When no epoch beats the warm start, the job keeps the warm start's weights, so retraining never registers a worse model, but it does not produce a better one either.

- Ruled out: BatchNorm running statistics. Fine-tuning now keeps the warm start's statistics (`freeze_batchnorm` in `configs/fine_tune.yaml`). A controlled rerun on the same inputs ended with the same drop.
- Not tested: the learning rate (AdamW starts with no warmup at 1e-4), and the mismatch between the data and the score. The released Label batches come from Mekong and Somalia, but the epoch is chosen on val, which has only Spain and Sri-Lanka. A model that improves on the new Events can still score lower on val.

**The U-Net is not shown to generalise to a new Event better than the Otsu Baseline.** On the official Test split, drawn from the same Events as train, U-Net v3 scores pooled IoU 0.663 against the Baseline's 0.377. On the Bolivia set, the one Event held out of all training (15 Chips), it scores 0.618 against 0.624. The 95% bootstrap CI of the difference is [-0.075, +0.079]. The ablation sweep's best variant (v4) gave the same pattern: 0.606 on Bolivia, CI [-0.117, +0.077]. The Evaluation gate requires a gain on both, so the Otsu Baseline stays Champion, and batch inference, which runs on new floods, uses it.

- With 15 Chips from one flood, the Bolivia set cannot tell "no better" from "somewhat better". The result is "not shown to be better", not "shown to be no better".
- The gate thresholds were fixed before the first gate run, and models are not tuned against the Bolivia set: each further attempt would turn the hold-out into a selection set.

**Retraining starts by hand, on purpose.** `check_retrain` writes Retrain requests automatically, but nothing starts the `retraining` job when one appears: it is run by hand and then answers every open request. Free Edition shuts compute down for the rest of the day (in extreme cases the month) when an account exceeds its usage quota, and the [limits page](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) does not state the quota. A fine-tune takes up to 2 h, so it runs on a day chosen for it rather than after any 06:00 inference run.
