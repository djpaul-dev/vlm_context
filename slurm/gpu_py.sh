#!/bin/bash
#SBATCH --job-name=vc-gpu
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G                  # Gemma-12B peaked at 24 GB host RAM while loading
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Run one GPU Python script: sbatch --export=ALL,VLMCTX_MODEL=<hf id> slurm/gpu_py.sh scripts/x.py args
# Scripts must be resumable (burst jobs can be requeued).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1
echo "model=${VLMCTX_MODEL:-default} restart=${SLURM_RESTART_COUNT:-0} args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
