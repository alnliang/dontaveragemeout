#!/bin/bash
# Queue everything that is still missing for Experiments 1 and 2 on gold dev, gold held-out and silver, plus the CPU
# finalize job that runs once all GPU chains have ended. Run once from the repo root on CARC (HF_HOME exported).
# Usage: bash jobs/pipeline.sh [JOB_ID ...]   (last job of each chain already queued; default = the dev jobs)
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds Qwen/Qwen3-8B}"
mkdir -p outputs/pipeline
existing=("$@"); [ ${#existing[@]} -eq 0 ] && existing=(14231536 14231537 14231539)
ids=("${existing[@]}")
chain() { # n script args... -> prints the last job id
  bash jobs/chain.sh "$@" | tee -a outputs/pipeline/jobs.txt | tail -1 | awk '{print $NF}'; }
EP=scripts/extract_experiment_activations.py; RC=scripts/run_combinations.py
ids+=("$(chain 1 $EP --source pairs --split heldout)")
ids+=("$(chain 2 $RC --split heldout)")
ids+=("$(chain 2 $EP --source pairs --split silver)")
ids+=("$(chain 3 $RC --split silver)")
dep=$(IFS=:; echo "${ids[*]}")
fin=$(sbatch --parsable --dependency="afterany:$dep" --export=ALL jobs/finalize.sbatch)
echo "finalize: $fin (after $dep)" | tee -a outputs/pipeline/jobs.txt
