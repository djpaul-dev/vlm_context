#!/bin/bash
#SBATCH --job-name=vc-analyze
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Tables + figures from outputs/*.jsonl -> outputs/report/. CPU only.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python scripts/analyze.py "$@"
