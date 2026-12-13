# Roihu environment

One Tykky container for all Roihu jobs (raw-GRD processing, scene downloads, later sweeps).
Tykky packs the conda environment into a few files, which suits Lustre better than a venv's
many small files. Repo code is **not** in the container: jobs put `src/` on `PYTHONPATH`
(`slurm/activate_env.sh`), so a `git pull` needs no rebuild.

## Build (once, on a compute node via `sinteractive`, as CSC documents)

```bash
ssh roihu-cpu.csc.fi
cd <repo>                                   # the clone used for sbatch
sinteractive --account <project> --time 1:00:00 --cores 8
module purge
module load tykky
mkdir -p /projappl/<project>/sarflood-env
conda-containerize new --mamba --prefix /projappl/<project>/sarflood-env roihu/environment.yml
exit                                        # leave the interactive session
```

Add `export SARFLOOD_ENV=/projappl/<project>/sarflood-env` to `~/.sarflood.env`.

## Check

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> slurm/env_check.sh
```

The job writes `roihu/environment.lock.txt` (exact resolved versions). Commit it.

## Download GRD products (parity + inference scenes)

Add `export SARFLOOD_GRD_DIR=/scratch/<project>/sarflood/grd` to `~/.sarflood.env`, then:

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> slurm/download_grd.sh
```

About 33 GB for the 18 products in `configs/`. Scratch is cleaned after 90–180 days, so
the SAFE folders are a cache that the job can always recreate.

## Raw path: one parity Product → Scene

Needs the parity Products from the download job. Add
`export SARFLOOD_SCENE_DIR=/scratch/<project>/sarflood/scenes` to `~/.sarflood.env`, then:

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> slurm/raw_path.sh Ghana_141910
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqMem,AllocCPUS
```

Writes `$SARFLOOD_SCENE_DIR/parity/<chip>_<product>.tif` (the Scene) and `<…>.dem.tif` (the
DEM on the Scene grid). The job reads the Scene back through the inference input contract and
fails if it breaks it. It also downloads the POEORB from ESA STEP, the NASADEM tiles from
Planetary Computer and the EGM96 geoid grid from cdn.proj.org, so compute nodes need outbound HTTPS.

## Parity check: all parity Products → Scenes → compare with the GEE Chips

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> slurm/parity_check.sh
```

Runs the Raw path on each Chip in `configs/parity_products.yaml`, then
`scripts/parity_check.py`, which reads each Chip from the public Sen1Floods11 bucket. It writes
`$SARFLOOD_SCENE_DIR/parity/check/`: `parity.json`, `<chip>_diff.tif` (Scene − Chip, dB, on
the Chip grid) and `<chip>_diff_{vv,vh}.png` (−3 dB blue … +3 dB red, black = no data). The job
exits 1 when a Chip fails (median |Δ| ≥ 1 dB in a polarisation).

## Inference Products → Scenes → `landing/`

Needs the inference Products from the download job. One array task per Product in
`configs/inference_products.yaml`; each Scene covers its EMS AOI box cut to the Product's footprint:

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> slurm/inference_products.sh
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqMem,AllocCPUS
# on the login node, with the container's Python:
PATH="$SARFLOOD_ENV/bin:$PATH" PYTHONPATH=src \
    python scripts/run_inference_products.py report --scene-dir "$SARFLOOD_SCENE_DIR/inference"
```

Writes `$SARFLOOD_SCENE_DIR/inference/<activation>_AOI<nn>_<product>.tif` and one
`outcomes/<scene>.json` per task, also when the task fails. The report lists every Product as
OK (size, POEORB file, runtime, peak memory), FAILED (with the reason) or MISSING (no outcome:
never ran, or killed, e.g. out of memory: check `sacct`). It exits 1 unless all 14 are OK.
Rerun only what failed with `--array=<indices>`; done Products are skipped anyway.

Then upload the Scenes. Add `export DATABRICKS_HOST=…` and `export DATABRICKS_TOKEN=…` (the PAT)
to `~/.sarflood.env`:

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> slurm/upload_scenes.sh sarflood_dev
```

Only Scenes with an OK outcome are uploaded. Rerunnable: a Scene already in `landing/` with the
same size is skipped. One with the same name and another size is never overwritten, and the job
fails naming it.

## Rebuild after changing `environment.yml`

Same as the build, but remove the old installation first (`rm -rf /projappl/<project>/sarflood-env`),
so the yml stays the single source of truth. Then rerun the check job.

## Update (e.g. PyTorch on Day 5)

```bash
conda-containerize update /projappl/<project>/sarflood-env --post-install <script.sh>
```

Run it in `sinteractive` like the build, then rerun the check job.

## Ablation sweep (ticket 13)

18 variants of `configs/sweep.yaml` (Dataset version v1/v2 × encoder × channels) as one Slurm
array; every task logs to the shared Databricks experiment without registering. Needs the
container with torch (`env_check` lists torch, torchvision and segmentation_models_pytorch at
the `requirements/torch-cpu.txt` versions), `SARFLOOD_PATCHES_DIR` holding `manifests/` and
the Patch folders of v1 and v2, and Databricks auth in `~/.sarflood.env`.

```bash
source ~/.sarflood.env
sbatch --account=<project> --partition=<partition> --array=0 slurm/ablation_sweep.sh   # timing
sbatch --account=<project> --partition=<partition> --array=1-17 slurm/ablation_sweep.sh
```

Rerun a failed variant with `--array=<i>`; selection takes each variant's latest finished run.
Then the `sweep_select_and_gate` bundle job registers the best on val as `@challenger` and
gates it. The Databricks token in `~/.sarflood.env` must belong to the user the bundle jobs run
as: both log to `/Users/<that user>/sarflood`.
