#!/bin/bash
#SBATCH --job-name=dvk-scale
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=02:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# sbatch --export=ALL,VLMCTX_MODEL=<hf id>[,HFC=home] scale/gpu.sh scale/<script>.py args
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1
if [ "${HFC:-}" = "home" ]; then export HF_HUB_CACHE=$SLURM_SUBMIT_DIR/runs/hf_hub; fi
echo "model=${VLMCTX_MODEL:-default} host=$(hostname) args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
