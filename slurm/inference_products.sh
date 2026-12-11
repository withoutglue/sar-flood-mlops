#!/bin/bash
#SBATCH --job-name=sarflood-inference-products
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --array=0-13
#SBATCH --output=slurm-%x-%A_%a.out

# Raw path on the inference Products (configs/inference_products.yaml), one array task each:
# its EMS AOI box cut to the Product's footprint -> one Scene. Every task writes an outcome
# JSON, also on failure; `scripts/run_inference_products.py report` lists them all afterwards.
# Rerunnable: Products with a Scene and a successful outcome are skipped.
# Needs the inference Products downloaded (slurm/download_grd.sh). Fetches POEORB, NASADEM and
# the EGM96 grid like slurm/raw_path.sh. Memory is sized for the largest AOI (Coimbra, 270 Mpx).
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_GRD_DIR:?export SARFLOOD_GRD_DIR=/scratch/<project>/sarflood/grd (see roihu/README.md)}"
: "${SARFLOOD_SCENE_DIR:?export SARFLOOD_SCENE_DIR=/scratch/<project>/sarflood/scenes (see roihu/README.md)}"
export PROJ_NETWORK=ON

python scripts/run_inference_products.py run --index "$SLURM_ARRAY_TASK_ID" \
    --grd-dir "$SARFLOOD_GRD_DIR" --scene-dir "$SARFLOOD_SCENE_DIR/inference"
