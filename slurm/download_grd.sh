#!/bin/bash
#SBATCH --job-name=sarflood-download-grd
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=slurm-%x-%j.out

# Parity + inference GRD products (~1.8 GB each) from Planetary Computer into SAFE folders on
# scratch, each then opened with xarray-sentinel. Rerunnable: complete files are skipped.
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_GRD_DIR:?export SARFLOOD_GRD_DIR=/scratch/<project>/sarflood/grd (see roihu/README.md)}"

python scripts/download_grd.py --dest "$SARFLOOD_GRD_DIR"
du -sh "$SARFLOOD_GRD_DIR"/*
