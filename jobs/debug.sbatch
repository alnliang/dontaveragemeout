#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --output=slurm-%j.out
# One chunk (<1 h) of a resumable run. Usage (repo root): sbatch jobs/debug.sbatch scripts/exp1_behavior_run.py --split dev
# --time-budget is added here: the script saves partial results and exits at 3000 s; the next chained job resumes.
# A run that is already complete exits at once ("ALREADY COMPLETE").
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
python "$@" --time-budget "${TIME_BUDGET:-3000}"
