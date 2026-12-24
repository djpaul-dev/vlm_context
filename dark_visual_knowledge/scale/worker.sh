#!/bin/bash
#SBATCH --job-name=dvk-worker
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=11:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# GPU worker for the scaled run: sbatch scale/worker.sh (submit several; they share the task list).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
echo "worker $SLURM_JOB_ID host=$(hostname) $(date)"; df -h "${TMPDIR:-/local}" | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv
python scale/worker.py
