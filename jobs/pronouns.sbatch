#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --job-name=pl-pronouns
#SBATCH --output=slurm-%j.out
# Supporting pronoun run (about 54 short texts, three splits). Resumable; a finished split exits at once.
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
for s in dev heldout silver; do
  python scripts/extract_experiment_activations.py --source pronouns --split $s --time-budget 900
done
