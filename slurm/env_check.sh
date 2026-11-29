#!/bin/bash
#SBATCH --job-name=sarflood-env-check
#SBATCH --account=PROJECT_PLACEHOLDER
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=slurm-%x-%j.out

# Container check: every package and CLI imports, the resolved versions are written to
# roihu/environment.lock.txt, then the Day 1 network + MLflow round trip runs from the container.
set -euo pipefail
source slurm/activate_env.sh

python -m sarflood.env_check
python -m pip list --format=freeze > roihu/environment.lock.txt
python scripts/roihu_check.py
