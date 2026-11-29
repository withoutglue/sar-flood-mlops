# Sourced by every Slurm job script: puts the Tykky container first on PATH and the repo's
# code on PYTHONPATH, then runs from the repo root (the directory sbatch was called from).
: "${SARFLOOD_ENV:?export SARFLOOD_ENV=/projappl/<project>/sarflood-env (see roihu/README.md)}"
export PATH="$SARFLOOD_ENV/bin:$PATH"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$SLURM_SUBMIT_DIR"
