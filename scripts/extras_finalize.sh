#!/bin/bash
# This is the CPU stage of the extra runs (pronoun and detail-only inputs that support Experiments 1 and 2).
# For each split it scores the saved activations with the main pipeline's fitted axes (outputs/identity_axes, needed first),
# writes the pronoun readouts, and then runs scripts/compare_sets.py once.
# Input is outputs/activations/experiments/{pronouns,detailonly}_<split>. Output is outputs/identity_axes/*.csv,
# the compare_sets results, and outputs/pipeline/EXTRAS_DONE.txt (or EXTRAS_FAILED.txt with the failed step).
# It is safe to run again, because existing score files are kept. It is started by scripts/extras_driver.sh.
set -euo pipefail
P=outputs/pipeline; mkdir -p $P
log() { echo "$(date +%FT%T) $*" | tee -a $P/extras_log.txt; }
trap 'rc=$?; [ $rc -ne 0 ] && { echo "step failed: ${STEP:-?} (exit $rc)" > $P/EXTRAS_FAILED.txt; log "FAILED ${STEP:-?}"; }' EXIT
for s in dev heldout silver; do
  STEP=pronouns_$s
  [ -f outputs/identity_axes/pronouns_${s}.csv ] || python scripts/exp1_analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/pronouns_$s --scores-out outputs/identity_axes/pronouns_${s}.csv
  python scripts/exp1_pronoun_readout.py --split $s
  STEP=detailonly_scores_$s
  [ -f outputs/identity_axes/detailonly_${s}.csv ] || python scripts/exp1_analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/detailonly_$s --scores-out outputs/identity_axes/detailonly_${s}.csv
  log "extras done: $s"
done
STEP=compare_sets
python scripts/compare_sets.py
STEP=done
echo "finished $(date +%FT%T) at $(git rev-parse --short HEAD)" > $P/EXTRAS_DONE.txt
log "EXTRAS DONE"
