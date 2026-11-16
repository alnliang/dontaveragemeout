#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=oneweek
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH -J pl-extras
#SBATCH --output=slurm-%j.out
# This job runs the driver and the CPU finalize step of the extra runs (pronoun and detail-only inputs that support Experiments 1 and 2).
# It sets HF_HOME (the model cache), moves to the submit folder, activates the virtual environment and runs scripts/extras_driver.sh.
# Input is the main pipeline's outputs; output is the extra runs under outputs/experiments and the files in outputs/pipeline.
# Usage (repo root, HF_HOME exported): sbatch --export=ALL jobs/extras_driver.sbatch
set -uo pipefail
export HF_HOME="${HF_HOME:-/project2/vsharan_1986/aqliang/hf}"
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
exec bash scripts/extras_driver.sh
