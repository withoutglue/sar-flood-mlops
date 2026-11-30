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

## Rebuild after changing `environment.yml`

Same as the build, but remove the old installation first (`rm -rf /projappl/<project>/sarflood-env`),
so the yml stays the single source of truth. Then rerun the check job.

## Update (e.g. PyTorch on Day 5)

```bash
conda-containerize update /projappl/<project>/sarflood-env --post-install <script.sh>
```

Run it in `sinteractive` like the build, then rerun the check job.
