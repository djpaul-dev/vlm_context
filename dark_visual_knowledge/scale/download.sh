#!/bin/bash
#SBATCH --job-name=dvk-dl
#SBATCH --account=edu
#SBATCH --partition=edu1,short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Download model weights into the home HF cache (runs/hf_hub; scratch is nearly full).
# Usage (from dark_visual_knowledge/): sbatch scale/download.sh Qwen/Qwen2.5-VL-7B-Instruct
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export HF_HUB_CACHE=$SLURM_SUBMIT_DIR/runs/hf_hub
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_TOKEN=$(cat /insomnia001/depts/free/users/dp3449/vlm_context/hf/token)
for m in "$@"; do
  for try in 1 2 3; do
    python -c "from huggingface_hub import snapshot_download; p=snapshot_download('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','*.py','*.tiktoken']); print('OK', '$m', p)" && break
    echo "retry $try for $m"; sleep 30
  done
done
