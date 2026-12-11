#!/bin/bash
#SBATCH --job-name=sarflood-upload-scenes
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=slurm-%x-%j.out

# Inference Scenes -> the `landing` Volume through the Databricks Files API.
# Usage: sbatch ... slurm/upload_scenes.sh [schema]   (default sarflood_dev)
# Rerunnable: Scenes already there with the same size are skipped; a same-named Scene with
# another size is never overwritten and fails the job.
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_SCENE_DIR:?export SARFLOOD_SCENE_DIR=/scratch/<project>/sarflood/scenes (see roihu/README.md)}"
: "${DATABRICKS_HOST:?export DATABRICKS_HOST and DATABRICKS_TOKEN (see roihu/README.md)}"
: "${DATABRICKS_TOKEN:?export DATABRICKS_TOKEN (see roihu/README.md)}"

python scripts/upload_scenes.py --scene-dir "$SARFLOOD_SCENE_DIR/inference" \
    --catalog workspace --schema "${1:-sarflood_dev}"
