#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
# Runs one Python script on one A40 GPU in the CARC gpu partition, with up to eight hours.
# It is the plain, single-job wrapper with no time budget, used for probe-site calibration and for full runs of Experiment 1 and Experiment 2.
# It needs HF_HOME to point at the cache that holds the Qwen3-8B model, and runs offline.
# Input is a script path and its arguments; output is whatever that script writes, plus slurm-<jobid>.out.
# Usage (from the repo root): sbatch jobs/discovery.sbatch scripts/site_check_model.py [args...]
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
python "$@"
