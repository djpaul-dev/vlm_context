#!/bin/bash
#SBATCH --job-name=vc-prepare
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Download dataset labels, 350 photos, model weights; build items.jsonl. CPU only.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
# The Xet CDN client fails repeatedly from compute nodes; plain HTTP downloads resume reliably.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
python scripts/prepare_data.py
