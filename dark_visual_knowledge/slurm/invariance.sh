#!/bin/bash
#SBATCH --job-name=dvk-inv
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1 DVK_OUT=/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs
python scripts/invariance.py
DVK_FP32=1 python scripts/invariance.py
