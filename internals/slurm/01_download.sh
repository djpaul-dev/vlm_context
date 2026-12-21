#!/bin/bash
#SBATCH --job-name=vi-download
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# R0 step 4: download DJ's dataset files and the model (brief section 6), then run the checks.
# CPU only, with internet. Modelled on slurm/01_prepare.sh (DJ), but it does NOT run
# scripts/prepare_data.py: items.jsonl and the photos come from DJ's Hugging Face dataset as they are.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
# The Xet CDN client fails repeatedly from compute nodes; plain HTTP downloads resume reliably.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
python internals/scripts/r0_download.py
export HF_HUB_OFFLINE=1
python internals/scripts/r0_checks.py
