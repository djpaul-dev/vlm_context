#!/bin/bash
#SBATCH --job-name=v1-dl8b
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# V1 Stage 6 steps 1 and 4: Qwen3-VL-8B-Instruct at the revision DJ pinned, into ~/vlm_context_data/hf/hub,
# and DJ's published 8B scores, into ~/vlm_context_data/dj. No other model.
#   sbatch internals/slurm/04_download_8b.sh
# Modelled on 01_download.sh. env.sh points the model cache at scratch and switches the Hub off;
# both are changed here, after it, because scratch is read-only and this job needs the Hub.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
export HF_HUB_CACHE=$HOME/vlm_context_data/hf/hub
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET=1        # as in 01_download.sh: the Xet client fails from compute nodes
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1   # public files, fetched without a token
mkdir -p "$HF_HUB_CACHE"
python -B internals/scripts/v1_download_8b.py
