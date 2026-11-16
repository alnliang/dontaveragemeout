#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --job-name=pl-pronouns
#SBATCH --output=slurm-%j.out
# CARC job for the pronoun supporting run of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
# It runs scripts/extract_experiment_activations.py on one GPU for the dev, heldout and silver splits (about 54 short texts in all) to save model activations.
# Output goes to outputs/activations/experiments/pronouns_<split> and outputs/experiments/pronouns_<split>. It is resumable with a 900 second budget per split, and a finished split exits at once.
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
for s in dev heldout silver; do
  python scripts/extract_experiment_activations.py --source pronouns --split $s --time-budget 900
done
