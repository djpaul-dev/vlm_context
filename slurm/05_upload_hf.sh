#!/bin/bash
#SBATCH --job-name=vc-upload
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Upload data + outputs to the HF dataset. Needs a write token in $HF_HOME/token (chmod 600).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_DISABLE_XET=1   # Xet CDN is unreliable from compute nodes; use plain LFS
for i in $(seq 10); do   # resumable: each pass skips files already uploaded
  if python scripts/upload_hf.py "$@"; then exit 0; fi
  echo "pass $i failed or stalled; retrying in 30 s"; sleep 30
done
exit 1
