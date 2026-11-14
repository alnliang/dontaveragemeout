#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
# CPU stage of the automatic pipeline (see jobs/pipeline.sh). Usage (repo root): sbatch jobs/finalize.sbatch
set -uo pipefail
export HF_HOME="${HF_HOME:-/project2/vsharan_1986/aqliang/hf}"
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
exec bash scripts/finalize_pipeline.sh
