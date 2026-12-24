#!/bin/bash
#SBATCH --job-name=dvk-sam3abs
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export HF_HUB_OFFLINE=1
python scale/absent_check.py
