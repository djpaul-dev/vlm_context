#!/bin/bash
#SBATCH --job-name=dvk-pilot
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Phase-0 pilot for one model (set VLMCTX_MODEL): invariance check, extraction on <=50 items per
# source, patching sweep on 6 items per source. All steps resumable.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1
export DVK_OUT=/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs
echo "model=${VLMCTX_MODEL:-default} restart=${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/invariance.py
python scripts/extract.py --name pilot --limit-items 50
python scripts/patch.py --name pilot --limit-items 6 --split train,val,test --layer-step 4
