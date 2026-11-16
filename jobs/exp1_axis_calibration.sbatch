#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --output=slurm-%j.out
# CARC job for Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
# It runs scripts/exp1_extract_axis_calibration.py on one GPU to save model activations (the numbers a layer holds) for the 84 calibration statements.
# It needs the frozen probe site in outputs/probes, and writes the cache to outputs/activations/axis_calibration. It takes a few minutes.
# Usage from the repo root with HF_HOME set: sbatch jobs/exp1_axis_calibration.sbatch
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
python scripts/exp1_extract_axis_calibration.py
