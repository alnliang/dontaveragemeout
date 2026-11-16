#!/bin/bash
# CPU stage of the automatic pipeline, run by scripts/pipeline_driver.sh once all GPU runs are complete. It fits the identity axes, scores the test split, and runs the Experiment 1 and Experiment 2 analyses on the dev, heldout and silver splits.
# Most steps are skipped when their output file already exists, so a rerun is safe; the pronoun readout and compare_sets run again every time.
# Steps: 1 completeness check (the driver resubmits missing GPU work), 2 axis fit, validation and test scoring, 3 scores and analyses per split, 4 optional pronoun readouts, 5 compare_sets, 6 write DONE.txt.
# Input: outputs/activations, outputs/experiments, outputs/combinations. Output: outputs/identity_axes, outputs/combinations/<split>/analysis*, and outputs/pipeline/DONE.txt. Only the completeness check writes outputs/pipeline/FAILED.txt; because the script does not use set -e, a later step that fails does not stop the run, and DONE.txt is still written.
set -uo pipefail
P=outputs/pipeline; mkdir -p $P
log() { echo "$(date +%FT%T) $*" | tee -a $P/log.txt; }
trap 'rc=$?; [ $rc -ne 0 ] && { echo "step failed: ${STEP:-?} (exit $rc)" > $P/FAILED.txt; log "FAILED ${STEP:-?}"; }' EXIT
EP=scripts/extract_experiment_activations.py; RC=scripts/exp2_run_combinations.py
SPLITS="dev heldout silver"

STEP=completeness
missing=()
[ -f outputs/activations/axis_calibration/manifest.json ] || missing+=(axis)
for s in $SPLITS; do
  [ -f outputs/experiments/$s/complete.json ] || missing+=(pairs:$s)
  [ -f outputs/combinations/$s/complete.json ] || missing+=(combos:$s)
done
if [ ${#missing[@]} -gt 0 ]; then echo "incomplete: ${missing[*]}" > $P/FAILED.txt; trap - EXIT; exit 1; fi

STEP=fit_axes
if [ ! -f outputs/identity_axes/val_report.json ]; then python scripts/exp1_analyze_identity_axes.py && log "fit + val done"; fi
STEP=score_test
if ! ls outputs/identity_axes/test_* >/dev/null 2>&1; then python scripts/exp1_analyze_identity_axes.py --score-test && log "test scored once"; fi

for s in $SPLITS; do
  STEP=pairs_$s
  [ -f outputs/identity_axes/pairs_${s}.csv ] || python scripts/exp1_analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/$s --conditions outputs/experiments/$s/conditions.csv \
    --scores-out outputs/identity_axes/pairs_${s}.csv
  STEP=combos_axis_scores_$s
  [ -f outputs/identity_axes/combinations_${s}.csv ] || python scripts/exp1_analyze_identity_axes.py \
    --activation-cache outputs/activations/combinations/$s --scores-out outputs/identity_axes/combinations_${s}.csv
  STEP=combos_axes_$s
  [ -f outputs/combinations/$s/analysis_axes/speaker_effects.csv ] || python scripts/exp2_analyze_combinations.py --split $s \
    --input-dir outputs/combinations/$s --scores outputs/identity_axes/combinations_${s}.csv \
    --out outputs/combinations/$s/analysis_axes
  STEP=combos_probes_$s
  [ -f outputs/combinations/$s/analysis/speaker_effects.csv ] || python scripts/exp2_analyze_combinations.py --split $s \
    --input-dir outputs/combinations/$s
  log "analyses done: $s"
done

# Supporting pronoun run (optional: only splits whose job finished)
for s in $SPLITS; do
  STEP=pronouns_$s
  if [ -f outputs/experiments/pronouns_$s/complete.json ]; then
    [ -f outputs/identity_axes/pronouns_${s}.csv ] || python scripts/exp1_analyze_identity_axes.py \
      --activation-cache outputs/activations/experiments/pronouns_$s --scores-out outputs/identity_axes/pronouns_${s}.csv
    python scripts/exp1_pronoun_readout.py --split $s
  else log "pronouns_$s not finished: skipped"; fi
done

STEP=compare_sets
python scripts/compare_sets.py
STEP=done
{ echo "finished $(date +%FT%T) at $(git rev-parse --short HEAD)"; echo "smoke:"; tail -12 "${SMOKE_OUT:-smoke2-14231494.out}" 2>/dev/null || echo "no smoke output"; } > $P/DONE.txt
log "DONE"
