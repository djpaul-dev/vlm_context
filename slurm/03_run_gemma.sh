#!/bin/bash
#SBATCH --job-name=cs-gemma
#SBATCH --account=edu
#SBATCH --partition=short,burst    # start wherever a GPU frees up first
#SBATCH --requeue                  # burst jobs can be preempted; run.py resumes from written rows
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G                  # 24 GB of weights pass through host memory while loading
#SBATCH --gres=gpu:1               # gemma-4-12B-it (24 GB bf16) fits on one 48 GB GPU
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# Gemma 4 (default 12B-it). One array task per line of a task file:
#   sbatch --array=1-$(wc -l < slurm/tasks/gemma.txt) slurm/03_run_gemma.sh slurm/tasks/gemma.txt
# For gemma-4-31B-it (62 GB): add  --gres=gpu:2 --mem=96G --export=ALL,CAPSWAY_MODEL=google/gemma-4-31B-it
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1
export CAPSWAY_MODEL=${CAPSWAY_MODEL:-google/gemma-4-12B-it}
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "model=$CAPSWAY_MODEL task=$SLURM_ARRAY_TASK_ID restart=${SLURM_RESTART_COUNT:-0} args: $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run.py $ARGS
