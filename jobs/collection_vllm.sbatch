#!/bin/bash
#SBATCH --account=vsharan_1986
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
# Usage (from the repo root): sbatch [--gres=gpu:a100:2 --constraint=a100-80gb] jobs/collection_vllm.sbatch \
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
