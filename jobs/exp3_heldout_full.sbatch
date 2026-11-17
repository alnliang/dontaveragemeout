#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100|l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
# From the repo root:
# sbatch jobs/exp3_heldout_full.sbatch INPUT_DIRECTORY NEW_RUN_DIRECTORY [AXIS_DIRECTORY]
# Uses the existing Qwen cache and frozen Experiment 1 semantic axes. Does not fit anything.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: sbatch jobs/exp3_heldout_full.sbatch INPUT_DIRECTORY NEW_RUN_DIRECTORY [AXIS_DIRECTORY]" >&2
    exit 2
fi
: "${HF_HOME:?set HF_HOME to the existing cache that holds Qwen/Qwen3-8B}"
export HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
EXP3_INPUT_DIR="$1"
EXP3_RUN_DIR="$2"
EXP3_AXIS_DIR="${3:-outputs/identity_axes}"
test -f "$EXP3_INPUT_DIR/conditions.csv"
if [[ -e "$EXP3_RUN_DIR/analysis" ]]; then
    echo "Analysis output already exists. Use a new run directory; existing results were left intact." >&2
    exit 2
fi
python - "$EXP3_AXIS_DIR" "$EXP3_INPUT_DIR/conditions.csv" <<'PY'
import sys
from averagemeout.data import read_csv_exact
from averagemeout.exp1_identity_axes import load_bundle
from averagemeout.exp3_inputs import validate_detail_conditions
load_bundle(sys.argv[1])
validate_detail_conditions(read_csv_exact(sys.argv[2]), split="heldout")
print("Frozen axes and held-out inputs loaded successfully.")
PY
python scripts/extract_experiment_activations.py \
    --source detailonly --split heldout \
    --conditions-file "$EXP3_INPUT_DIR/conditions.csv" \
    --axis-bundle "$EXP3_AXIS_DIR" \
    --cache-dir "$EXP3_RUN_DIR/activations" \
    --out "$EXP3_RUN_DIR/extraction" --time-budget 1200
if [[ ! -f "$EXP3_RUN_DIR/extraction/complete.json" ]]; then
    echo "Extraction paused before completion. Resubmit the same command to resume; no analysis was run." >&2
    exit 75
fi
python scripts/exp3_analyze_details.py \
    --conditions "$EXP3_RUN_DIR/extraction/conditions.csv" \
    --activation-cache "$EXP3_RUN_DIR/activations" \
    --token-cache "$EXP3_RUN_DIR/activations_detailtok" \
    --axis-dir "$EXP3_AXIS_DIR" --out "$EXP3_RUN_DIR/analysis"
echo "Read $EXP3_RUN_DIR/analysis/report.md for the first-case walkthrough."

