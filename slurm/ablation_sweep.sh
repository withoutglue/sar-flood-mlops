#!/bin/bash
#SBATCH --job-name=sarflood-ablation
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-17
#SBATCH --output=slurm-%x-%A_%a.out

# Ablation sweep (ticket 13): array task i trains variant i of configs/sweep.yaml with
# jobs/train_unet.py, the ticket-11 entrypoint, and logs it to Databricks MLflow without
# registering it. When every task has finished, run the sweep_select_and_gate bundle job.
# A failed task can be rerun alone (sbatch --array=<i> ...): selection takes each variant's
# latest finished run. Needs SARFLOOD_PATCHES_DIR (a copy of the patches Volume: manifests/
# and the folders of every Dataset version in the grid) and Databricks auth
# (DATABRICKS_HOST + DATABRICKS_TOKEN) in ~/.sarflood.env.
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_PATCHES_DIR:?export SARFLOOD_PATCHES_DIR=/scratch/<project>/sarflood/patches}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python jobs/train_unet.py workspace sarflood_dev water_mask \
    --sweep configs/sweep.yaml --variant "$SLURM_ARRAY_TASK_ID" \
    --patches-root "$SARFLOOD_PATCHES_DIR"
