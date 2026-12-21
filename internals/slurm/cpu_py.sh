#!/bin/bash
#SBATCH --job-name=vi-cpu
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Copy of slurm/cpu_py.sh (DJ) that sources internals/slurm/env.sh (Rach's scratch).
# Run one CPU Python script from the repo root: sbatch internals/slurm/cpu_py.sh internals/scripts/x.py args
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
export HF_HUB_OFFLINE=1
python "$@"
