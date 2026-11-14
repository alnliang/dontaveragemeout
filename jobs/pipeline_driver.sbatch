#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=oneweek
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH -J pl-driver
#SBATCH --output=slurm-%j.out
# Driver + CPU finalize of the automatic pipeline (see scripts/pipeline_driver.sh).
# Usage (repo root, HF_HOME exported): sbatch --export=ALL jobs/pipeline_driver.sbatch [LEGACY_JOB_ID ...]
set -uo pipefail
export HF_HOME="${HF_HOME:-/project2/vsharan_1986/aqliang/hf}"
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
exec bash scripts/pipeline_driver.sh "$@"
