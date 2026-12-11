#!/bin/bash
#SBATCH --job-name=vc-cpu
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Run one CPU Python script: sbatch [--export=ALL,VLMCTX_MODEL=<hf id>] slurm/cpu_py.sh scripts/x.py args
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1
python "$@"
