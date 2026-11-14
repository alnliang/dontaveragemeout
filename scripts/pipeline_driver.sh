#!/bin/bash
# Driver of the automatic pipeline (CPU, runs for days on `oneweek`). The debug QOS allows 5 submitted jobs per user,
# so instead of queueing everything it keeps the debug queue topped up: every 5 min, for each run that is not
# complete and has no active job, submit one resumable debug chunk (order: heldout pairs, heldout combinations,
# silver pairs, silver combinations, then anything missing for axis/dev). When all 7 outputs are complete it runs
# scripts/pipeline_finalize.sh. Usage: sbatch jobs/pipeline_driver.sbatch [LEGACY_JOB_ID ...]  (jobs queued by hand for
# axis/dev; the driver does not resubmit those runs while any of these ids is still queued or running).
set -uo pipefail
P=outputs/pipeline; mkdir -p $P
log() { echo "$(date +%FT%T) $*" | tee -a $P/log.txt; }
EP=scripts/extract_experiment_activations.py; RC=scripts/exp2_run_combinations.py
LEGACY="$*"; MAXSUB=8; SLEEP=${DRIVER_SLEEP:-300}; LIMIT=5
# name | completion marker | command
RUNS=(
"pairs-heldout|outputs/experiments/heldout/complete.json|$EP --source pairs --split heldout"
"combos-heldout|outputs/combinations/heldout/complete.json|$RC --split heldout"
"pairs-silver|outputs/experiments/silver/complete.json|$EP --source pairs --split silver"
"combos-silver|outputs/combinations/silver/complete.json|$RC --split silver"
"axis|outputs/activations/axis_calibration/manifest.json|AXIS"
"pairs-dev|outputs/experiments/dev/complete.json|$EP --source pairs --split dev"
"combos-dev|outputs/combinations/dev/complete.json|$RC --split dev"
)
legacy_active() { for j in $LEGACY; do [ -n "$(squeue -h -j "$j" 2>/dev/null)" ] && return 0; done; return 1; }
while true; do
  active=$(squeue -h -u "$USER" -p debug -o %j 2>/dev/null); n_active=$(echo "$active" | grep -c .)
  all_done=1; stuck=""
  for r in "${RUNS[@]}"; do
    IFS='|' read -r name marker cmd <<< "$r"
    [ -f "$marker" ] && continue
    all_done=0
    echo "$active" | grep -qx "pl-$name" && continue
    case $name in axis|*-dev) legacy_active && continue;; esac
    sent=$(cat $P/sub-$name 2>/dev/null || echo 0)
    if [ "$sent" -ge $MAXSUB ]; then stuck="$stuck $name"; continue; fi
    [ "$n_active" -ge $LIMIT ] && continue
    if [ "$cmd" = AXIS ]; then id=$(sbatch --parsable -J "pl-$name" --export=ALL jobs/exp1_axis_calibration.sbatch)
    else id=$(sbatch --parsable -J "pl-$name" --export=ALL jobs/debug.sbatch $cmd); fi
    [ -n "$id" ] || continue
    echo $((sent + 1)) > $P/sub-$name; n_active=$((n_active + 1)); log "submitted $name job $id (#$((sent + 1)))"
    echo "$name $id" >> $P/jobs.txt
  done
  if [ $all_done -eq 1 ]; then log "all runs complete; finalizing"; exec bash scripts/pipeline_finalize.sh; fi
  if [ -n "$stuck" ] && [ "$n_active" -eq 0 ] && ! legacy_active; then
    echo "still incomplete after $MAXSUB submissions:$stuck" > $P/FAILED.txt; log "FAILED$stuck"; exit 1; fi
  sleep "$SLEEP"
done
