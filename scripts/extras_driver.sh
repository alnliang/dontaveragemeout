#!/bin/bash
# Driver of the extra runs (pronouns, detail-only), CPU on `oneweek`. Same pattern as pipeline_driver.sh, but it
# starts only after the main pipeline's 7 GPU outputs exist, so the main runs keep priority. Every 5 min it submits
# one resumable debug chunk per unfinished run while fewer than 5 debug jobs exist; when all are complete it runs
# scripts/extras_finalize.sh. Usage: sbatch jobs/extras_driver.sbatch
set -uo pipefail
P=outputs/pipeline; mkdir -p $P
log() { echo "$(date +%FT%T) $*" | tee -a $P/extras_log.txt; }
EP=scripts/extract_experiment_activations.py
MAXSUB=8; SLEEP=${DRIVER_SLEEP:-300}; LIMIT=5
MAIN="outputs/experiments/dev outputs/experiments/heldout outputs/experiments/silver outputs/combinations/dev outputs/combinations/heldout outputs/combinations/silver"
RUNS=(
"pronouns-dev|outputs/experiments/pronouns_dev/complete.json|$EP --source pronouns --split dev"
"pronouns-heldout|outputs/experiments/pronouns_heldout/complete.json|$EP --source pronouns --split heldout"
"pronouns-silver|outputs/experiments/pronouns_silver/complete.json|$EP --source pronouns --split silver"
"detailonly-dev|outputs/experiments/detailonly_dev/complete.json|$EP --source detailonly --split dev"
"detailonly-heldout|outputs/experiments/detailonly_heldout/complete.json|$EP --source detailonly --split heldout"
"detailonly-silver|outputs/experiments/detailonly_silver/complete.json|$EP --source detailonly --split silver"
)
main_done() { for d in $MAIN; do [ -f $d/complete.json ] || return 1; done; [ -f outputs/activations/axis_calibration/manifest.json ]; }
while true; do
  if ! main_done; then sleep $SLEEP; continue; fi
  active=$(squeue -h -u "$USER" -p debug -o %j 2>/dev/null); n_active=$(echo "$active" | grep -c .)
  all_done=1; stuck=""
  for r in "${RUNS[@]}"; do
    IFS='|' read -r name marker cmd <<< "$r"
    [ -f "$marker" ] && continue
    all_done=0
    echo "$active" | grep -qx "pl-$name" && continue
    sent=$(cat $P/xsub-$name 2>/dev/null || echo 0)
    if [ "$sent" -ge $MAXSUB ]; then stuck="$stuck $name"; continue; fi
    [ "$n_active" -ge $LIMIT ] && continue
    id=$(sbatch --parsable -J "pl-$name" --export=ALL jobs/debug.sbatch $cmd)
    [ -n "$id" ] || continue
    echo $((sent + 1)) > $P/xsub-$name; n_active=$((n_active + 1)); log "submitted $name job $id (#$((sent + 1)))"
  done
  if [ $all_done -eq 1 ] && [ ! -f $P/DONE.txt ]; then sleep $SLEEP; continue; fi  # fitted axes come from the main finalize
  if [ $all_done -eq 1 ]; then log "extras complete; finalizing"; exec bash scripts/extras_finalize.sh; fi
  if [ -n "$stuck" ] && [ "$n_active" -eq 0 ]; then
    echo "still incomplete after $MAXSUB submissions:$stuck" > $P/EXTRAS_FAILED.txt; log "FAILED$stuck"; exit 1; fi
  sleep "$SLEEP"
done
