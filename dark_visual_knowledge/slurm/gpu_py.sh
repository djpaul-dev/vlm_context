#!/bin/bash
#SBATCH --job-name=dvk-gpu
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Run one GPU script from dark_visual_knowledge/ (submit from this directory):
#   sbatch --export=ALL,VLMCTX_MODEL=<hf id> slurm/gpu_py.sh scripts/x.py args
# Reuses ~/vlm_context/slurm/env.sh (conda env, HF cache). Scripts are resumable (burst requeue).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1
export DVK_OUT=${DVK_OUT_OVERRIDE:-/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs}
echo "model=${VLMCTX_MODEL:-default} restart=${SLURM_RESTART_COUNT:-0} args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
