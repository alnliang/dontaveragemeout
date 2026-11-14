#!/bin/bash
# CPU stage of the automatic pipeline. Idempotent: finished steps are skipped. Runs inside jobs/finalize.sbatch.
# 1 completeness check (resubmits missing GPU work, at most 3 rounds), 2 axis fit + val + test, 3 scoring and analyses,
# 4 compare_sets, 5 DONE.txt. A failing step writes outputs/pipeline/FAILED.txt.
set -uo pipefail
P=outputs/pipeline; mkdir -p $P
log() { echo "$(date +%FT%T) $*" | tee -a $P/log.txt; }
trap 'rc=$?; [ $rc -ne 0 ] && { echo "step failed: ${STEP:-?} (exit $rc)" > $P/FAILED.txt; log "FAILED ${STEP:-?}"; }' EXIT
EP=scripts/extract_experiment_activations.py; RC=scripts/run_combinations.py
SPLITS="dev heldout silver"

STEP=completeness
missing=()
[ -f outputs/activations/axis_calibration/manifest.json ] || missing+=(axis)
for s in $SPLITS; do
  [ -f outputs/experiments/$s/complete.json ] || missing+=(pairs:$s)
  [ -f outputs/combinations/$s/complete.json ] || missing+=(combos:$s)
done
if [ ${#missing[@]} -gt 0 ]; then
  round=$(cat $P/round 2>/dev/null || echo 0)
  log "incomplete: ${missing[*]} (round $round)"
  if [ "$round" -ge 3 ]; then echo "still incomplete after 3 rounds: ${missing[*]}" > $P/FAILED.txt; trap - EXIT; exit 1; fi
  echo $((round + 1)) > $P/round
  ids=()
  for m in "${missing[@]}"; do
    case $m in
      axis) ids+=("$(sbatch --parsable --export=ALL jobs/axis_cal.sbatch)");;
      pairs:*) ids+=("$(bash jobs/chain.sh 2 $EP --source pairs --split ${m#pairs:} | tee -a $P/jobs.txt | tail -1 | awk '{print $NF}')");;
      combos:*) ids+=("$(bash jobs/chain.sh 2 $RC --split ${m#combos:} | tee -a $P/jobs.txt | tail -1 | awk '{print $NF}')");;
    esac
  done
  dep=$(IFS=:; echo "${ids[*]}")
  sbatch --dependency="afterany:$dep" --export=ALL jobs/finalize.sbatch | tee -a $P/jobs.txt
  trap - EXIT; exit 0
fi

STEP=fit_axes
if [ ! -f outputs/identity_axes/val_report.json ]; then python scripts/analyze_identity_axes.py && log "fit + val done"; fi
STEP=score_test
if ! ls outputs/identity_axes/test_* >/dev/null 2>&1; then python scripts/analyze_identity_axes.py --score-test && log "test scored once"; fi

for s in $SPLITS; do
  STEP=pairs_$s
  [ -f outputs/identity_axes/pairs_${s}.csv ] || python scripts/analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/$s --conditions outputs/experiments/$s/conditions.csv \
    --scores-out outputs/identity_axes/pairs_${s}.csv
  STEP=combos_axis_scores_$s
  [ -f outputs/identity_axes/combinations_${s}.csv ] || python scripts/analyze_identity_axes.py \
    --activation-cache outputs/activations/combinations/$s --scores-out outputs/identity_axes/combinations_${s}.csv
  STEP=combos_axes_$s
  [ -f outputs/combinations/$s/analysis_axes/speaker_effects.csv ] || python scripts/analyze_combinations.py --split $s \
    --input-dir outputs/combinations/$s --scores outputs/identity_axes/combinations_${s}.csv \
    --out outputs/combinations/$s/analysis_axes
  STEP=combos_probes_$s
  [ -f outputs/combinations/$s/analysis/speaker_effects.csv ] || python scripts/analyze_combinations.py --split $s \
    --input-dir outputs/combinations/$s
  log "analyses done: $s"
done

STEP=compare_sets
python scripts/compare_sets.py
STEP=done
{ echo "finished $(date +%FT%T) at $(git rev-parse --short HEAD)"; echo "smoke:"; tail -12 "${SMOKE_OUT:-smoke2-14231494.out}" 2>/dev/null || echo "no smoke output"; } > $P/DONE.txt
log "DONE"
