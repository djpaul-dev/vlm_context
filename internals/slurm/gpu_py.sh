#!/bin/bash
#SBATCH --job-name=vi-gpu
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Copy of slurm/gpu_py.sh (DJ) that sources internals/slurm/env.sh (Rach's scratch).
# Run one GPU Python script from the repo root:
#   sbatch internals/slurm/gpu_py.sh internals/scripts/x.py args
# The card is pinned to the A6000, the one DJ used and the one Parity A and B were measured on,
# so every harness number comes from the same hardware. A6000 nodes are in partition short.
# Scripts must be resumable (burst jobs can be requeued).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
export HF_HUB_OFFLINE=1
echo "model=${VLMCTX_MODEL:-default} restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
