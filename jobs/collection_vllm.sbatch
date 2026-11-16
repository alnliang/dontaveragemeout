#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
# Runs scripts/run_vllm.py on a CARC GPU node (two A40 GPUs, four hours) for the notes data expansion (silver notes from transcripts).
# It answers a pipeline's requests with an open model served by vLLM (a fast local model server), offline from a cached model folder.
# Input: the arguments passed to sbatch (pipeline, model, narrators) and the model cache in HF_HOME, which must be set.
# Output: responses appended to outputs/collection/responses/<model>.jsonl and a slurm-<jobid>.out log in the repo root.
# Usage (from the repo root): sbatch jobs/collection_vllm.sbatch \
#   --pipeline P1 --model gemma4 --narrators dev
# Open models run in .venv-infer, which has vLLM; the main .venv pins an older torch.
set -euo pipefail
: "${HF_HOME:?set HF_HOME to the cache that holds the open models}"
export HF_HUB_OFFLINE=1
# GPU nodes have no CUDA compiler, so FlashInfer can't build its sampler; use vLLM's own.
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
.venv-infer/bin/python scripts/run_vllm.py "$@"
