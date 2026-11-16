#!/bin/bash
# Submits N chained copies of jobs/debug.sbatch, so a long resumable run goes on in many short chunks.
# It serves the Experiment 1 and Experiment 2 runs that save partial results and resume.
# Each job starts after the previous one ends, whatever its exit state, and prints its job number.
# Input is the number of chunks and the script with its arguments; output is the submitted jobs.
# Usage (repo root): bash jobs/chain.sh N scripts/exp1_behavior_run.py --split dev
set -euo pipefail
n=$1; shift
prev=""
for i in $(seq "$n"); do
  dep=(); [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  prev=$(sbatch --parsable "${dep[@]}" --export=ALL jobs/debug.sbatch "$@")
  echo "job $i/$n: $prev"
done
