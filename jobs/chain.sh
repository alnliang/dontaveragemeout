#!/bin/bash
# Submit N chained copies of jobs/debug.sbatch; each starts after the previous one ends (any exit state).
# Usage (repo root): bash jobs/chain.sh N scripts/run_exp1.py --split dev
set -euo pipefail
n=$1; shift
prev=""
for i in $(seq "$n"); do
  dep=(); [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  prev=$(sbatch --parsable "${dep[@]}" --export=ALL jobs/debug.sbatch "$@")
  echo "job $i/$n: $prev"
done
