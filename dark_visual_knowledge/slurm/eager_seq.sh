#!/bin/bash
#SBATCH --job-name=dvk-eager
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Step 6: lines FROM..TO of a task file, run one after another in one job (run.py resumes per row).
#   sbatch slurm/eager_seq.sh slurm/tasks_eager_gemma.txt 1 5
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1 DVK_ATTN=eager VLMCTX_MODEL=google/gemma-4-12B-it
nvidia-smi --query-gpu=name,memory.total --format=csv
for i in $(seq $2 $3); do
  ARGS=$(sed -n "${i}p" "$1"); echo "== task $i: $ARGS"
  python scripts/rerun_eager.py run.py $ARGS || echo "task $i FAILED"
done
