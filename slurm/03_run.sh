#!/bin/bash
#SBATCH --job-name=cs-run
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G                   # Qwen run peaked at 4.2 GB
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# Qwen3-VL-4B. One array task per line of a task file (arguments for scripts/run.py):
#   sbatch --array=1-$(wc -l < slurm/tasks/qwen.txt) slurm/03_run.sh slurm/tasks/qwen.txt
# Resumable: resubmitting skips rows already written.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1   # model is already cached; compute-node network is flaky
export CAPSWAY_MODEL=${CAPSWAY_MODEL:-Qwen/Qwen3-VL-4B-Instruct}
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "model=$CAPSWAY_MODEL task=$SLURM_ARRAY_TASK_ID args: $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run.py $ARGS
