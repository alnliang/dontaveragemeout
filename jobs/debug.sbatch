#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --output=slurm-%j.out
# Runs one short chunk (under one hour) of a resumable model job on one A40 GPU in the CARC debug partition.
# It serves the resumable runs of Experiment 1 and Experiment 2, whose scripts accept --time-budget and can stop and continue later.
# It adds --time-budget (3000 seconds by default) so the script saves its partial results and exits before the limit.
# The next chained job (see jobs/chain.sh) then resumes, and a run that is already complete exits at once.
# Input is a script path and its arguments; output is whatever that script writes, plus slurm-<jobid>.out.
# Usage (repo root): sbatch jobs/debug.sbatch scripts/exp1_behavior_run.py --split dev
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
python "$@" --time-budget "${TIME_BUDGET:-3000}"
