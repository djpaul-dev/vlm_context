#!/bin/bash
#SBATCH --job-name=dvk-csmoke
#SBATCH --account=edu
#SBATCH --partition=edu1,short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16
export VLMCTX_MODEL=Qwen/Qwen3-VL-4B-Instruct
python scale/cpu_smoke.py scale/extract_scale.py --name smoke_cpu --limit-items 3 --batch-size 3
python scale/cpu_smoke.py scale/cot.py --name cot_smoke_cpu --limit 3 --batch-size 3
