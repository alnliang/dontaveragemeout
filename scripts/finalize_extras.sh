#!/bin/bash
# CPU stage of the extras: pronoun readouts, detail-only axis scores, the cancel-vs-dimension analysis, compare_sets.
# Needs the main pipeline's fitted axes (outputs/identity_axes). Idempotent. Run by scripts/extras_driver.sh.
set -euo pipefail
P=outputs/pipeline; mkdir -p $P
log() { echo "$(date +%FT%T) $*" | tee -a $P/extras_log.txt; }
trap 'rc=$?; [ $rc -ne 0 ] && { echo "step failed: ${STEP:-?} (exit $rc)" > $P/EXTRAS_FAILED.txt; log "FAILED ${STEP:-?}"; }' EXIT
for s in dev heldout silver; do
  STEP=pronouns_$s
  [ -f outputs/identity_axes/pronouns_${s}.csv ] || python scripts/analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/pronouns_$s --scores-out outputs/identity_axes/pronouns_${s}.csv
  python scripts/pronoun_readout.py --split $s
  STEP=detailonly_scores_$s
  [ -f outputs/identity_axes/detailonly_${s}.csv ] || python scripts/analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/detailonly_$s --scores-out outputs/identity_axes/detailonly_${s}.csv
  STEP=decomposition_$s
  python scripts/analyze_cancel_vs_dimension.py --split $s
  log "extras done: $s"
done
STEP=compare_sets
python scripts/compare_sets.py
STEP=done
echo "finished $(date +%FT%T) at $(git rev-parse --short HEAD)" > $P/EXTRAS_DONE.txt
log "EXTRAS DONE"
