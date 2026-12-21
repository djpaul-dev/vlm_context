#!/bin/bash
#SBATCH --job-name=vi-gpu-v1
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# V1 Stage 6: a copy of gpu_py.sh that takes the model and the model cache from the environment.
# env.sh sets HF_HUB_CACHE to the 4B's cache on scratch, so the caller's value is kept and put back.
#   export HF_HUB_CACHE=$HOME/vlm_context_data/hf/hub VLMCTX_MODEL=Qwen/Qwen3-VL-8B-Instruct
#   export VLMCTX_OUT=$HOME/vlm_context_data/dj/outputs/qwen3-vl-8b-instruct     # DJ's 8B scores, read only
#   sbatch internals/slurm/gpu_py_v1.sh internals/scripts/x.py args
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${HF_HUB_CACHE:?set HF_HUB_CACHE before sbatch}" "${VLMCTX_MODEL:?set VLMCTX_MODEL before sbatch}"
keep_cache="$HF_HUB_CACHE"
source internals/slurm/env.sh
export HF_HUB_CACHE="$keep_cache" VLMCTX_MODEL HF_HUB_OFFLINE=1
[ -z "${VLMCTX_OUT:-}" ] || export VLMCTX_OUT
echo "model=$VLMCTX_MODEL cache=$HF_HUB_CACHE restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
