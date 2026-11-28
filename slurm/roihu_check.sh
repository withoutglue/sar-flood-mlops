#!/bin/bash
#SBATCH --job-name=sarflood-check
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "$SARFLOOD_VENV/bin/activate"
python scripts/roihu_check.py
