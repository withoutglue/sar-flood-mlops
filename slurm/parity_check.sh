#!/bin/bash
#SBATCH --job-name=sarflood-parity
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out

# Parity check: the Raw path on every parity Product (configs/parity_products.yaml), then each
# Scene against its GEE Chip. Exits 1 if any Chip fails the check (median |Δ| >= 1 dB).
# Needs the parity Products downloaded (slurm/download_grd.sh). Reads the Chips from the public
# Sen1Floods11 bucket, plus the Raw path's downloads (POEORB, NASADEM, EGM96 grid).
set -euo pipefail
source slurm/activate_env.sh
: "${SARFLOOD_GRD_DIR:?export SARFLOOD_GRD_DIR=/scratch/<project>/sarflood/grd (see roihu/README.md)}"
: "${SARFLOOD_SCENE_DIR:?export SARFLOOD_SCENE_DIR=/scratch/<project>/sarflood/scenes (see roihu/README.md)}"
export PROJ_NETWORK=ON

chips=$(python -c 'import yaml; print(*(c["chip_id"] for c in yaml.safe_load(open("configs/parity_products.yaml"))["chips"]))')
for chip in $chips; do
    echo "== Raw path: $chip"
    python scripts/run_raw_path.py --chip "$chip" \
        --grd-dir "$SARFLOOD_GRD_DIR" --out-dir "$SARFLOOD_SCENE_DIR/parity"
done
echo "== Parity check"
python scripts/parity_check.py --scene-dir "$SARFLOOD_SCENE_DIR/parity" \
    --out-dir "$SARFLOOD_SCENE_DIR/parity/check"
