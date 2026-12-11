#!/bin/bash
#SBATCH --job-name=sarflood-raw-path
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out

# Raw path on one parity Product: its Chip footprint plus a margin -> one Scene GeoTIFF.
# Usage: sbatch ... slurm/raw_path.sh [chip_id]   (default Ghana_141910)
# Needs the Product downloaded first (slurm/download_grd.sh). Fetches the POEORB from ESA STEP,
# NASADEM tiles from Planetary Computer and the EGM96 geoid grid from cdn.proj.org.
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_GRD_DIR:?export SARFLOOD_GRD_DIR=/scratch/<project>/sarflood/grd (see roihu/README.md)}"
: "${SARFLOOD_SCENE_DIR:?export SARFLOOD_SCENE_DIR=/scratch/<project>/sarflood/scenes (see roihu/README.md)}"
export PROJ_NETWORK=ON

python scripts/run_raw_path.py --chip "${1:-Ghana_141910}" \
    --grd-dir "$SARFLOOD_GRD_DIR" --out-dir "$SARFLOOD_SCENE_DIR/parity"
