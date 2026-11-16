#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=oneweek
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH -J pl-driver
#SBATCH --output=slurm-%j.out
# Slurm job that runs the automatic pipeline: it starts the driver (scripts/pipeline_driver.sh), which keeps the GPU jobs for Experiment 1 and Experiment 2 submitted and then runs the final CPU analysis.
# It asks for a CPU-only job on the oneweek queue for up to 2 days, sets the Hugging Face cache folder (HF_HOME) and the repo's Python environment, then replaces itself with the driver.
# Usage (repo root, HF_HOME exported): sbatch --export=ALL jobs/pipeline_driver.sbatch [LEGACY_JOB_ID ...]
# Output: slurm-<jobid>.out and the files in outputs/pipeline/.
set -uo pipefail
export HF_HOME="${HF_HOME:-/project2/vsharan_1986/aqliang/hf}"
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
exec bash scripts/pipeline_driver.sh "$@"
