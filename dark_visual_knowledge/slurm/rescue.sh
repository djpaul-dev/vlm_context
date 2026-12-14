#!/bin/bash
#SBATCH --job-name=dvk-rescue
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Stage B arms for one model (VLMCTX_MODEL), val+test units; resumable.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1 DVK_OUT=/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs
for arm in base instr see visual; do python scripts/rescue.py --arm $arm; done
