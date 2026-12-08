#!/bin/bash
#SBATCH --job-name=vc-dlmodel
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Download extra model weights (CPU only). Usage: sbatch slurm/01b_download_model.sh google/gemma-4-31B-it
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_DISABLE_XET=1          # Xet CDN client fails from compute nodes
export HF_HUB_DOWNLOAD_TIMEOUT=60
python scripts/download_model.py "$1"
