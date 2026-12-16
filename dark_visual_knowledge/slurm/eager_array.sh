#!/bin/bash
#SBATCH --job-name=dvk-eager
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# Step 6: original vlm_context run.py tasks for Gemma-4-12B with eager attention (outputs under runs/).
#   sbatch --array=1-$(wc -l < slurm/tasks_eager_gemma.txt)%4 slurm/eager_array.sh slurm/tasks_eager_gemma.txt
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1 DVK_ATTN=eager VLMCTX_MODEL=google/gemma-4-12B-it
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "task=$SLURM_ARRAY_TASK_ID restart=${SLURM_RESTART_COUNT:-0} args: $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/rerun_eager.py run.py $ARGS
