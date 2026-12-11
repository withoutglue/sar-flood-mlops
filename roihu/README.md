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

## Rebuild after changing `environment.yml`

Same as the build, but remove the old installation first (`rm -rf /projappl/<project>/sarflood-env`),
so the yml stays the single source of truth. Then rerun the check job.

## Update (e.g. PyTorch on Day 5)

```bash
conda-containerize update /projappl/<project>/sarflood-env --post-install <script.sh>
```

Run it in `sinteractive` like the build, then rerun the check job.
