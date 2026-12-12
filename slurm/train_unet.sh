#!/bin/bash
#SBATCH --job-name=sarflood-train-unet
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=slurm-%x-%j.out

# Train a U-Net Challenger on a copied Dataset version folder; logs to Databricks MLflow and
# registers @challenger, as jobs/train_unet.py does anywhere. Run the gate on Databricks next.
# Usage: sbatch ... slurm/train_unet.sh [dataset_version_name]   (default v1)
# Needs SARFLOOD_PATCHES_DIR (a copy of the patches Volume: manifests/ and the version's
# folder) and Databricks auth (DATABRICKS_HOST + DATABRICKS_TOKEN) in ~/.sarflood.env.
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_PATCHES_DIR:?export SARFLOOD_PATCHES_DIR=/scratch/<project>/sarflood/patches}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python jobs/train_unet.py workspace sarflood_dev water_mask "${1:-v1}" configs/unet.yaml \
    --patches-root "$SARFLOOD_PATCHES_DIR"
