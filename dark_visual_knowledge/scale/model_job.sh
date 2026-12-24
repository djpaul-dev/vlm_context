#!/bin/bash
#SBATCH --job-name=dvk-model
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# One model, one arm, self-contained on the node's local disk (home and scratch are at quota):
#   sbatch --export=ALL,VLMCTX_MODEL=<hf id>,ARM=main|cot,DL=0|1,BS=16,VARIANTS="noblur noblur350" scale/model_job.sh
# main: extract all scaled units (activations on $TMPDIR), run readout_scale.py for each variant on the GPU,
#       copy scores, meta and readout dirs (no activations) to runs/scale/<slug>/main/.
# cot:  generate + capture (activations written to home: runs/scale/<slug>/cot/, ~2-4 GB); readout is a separate job.
# DL=1: download the weights into $TMPDIR first (not in any cache).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../slurm/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR/scripts:$SLURM_SUBMIT_DIR/../src"
LOC=${TMPDIR:-/local/dvk_$SLURM_JOB_ID}
mkdir -p "$LOC"
SLUG=$(basename "$VLMCTX_MODEL" | tr '[:upper:]' '[:lower:]')
H=$SLURM_SUBMIT_DIR/runs/scale/$SLUG
echo "model=$VLMCTX_MODEL arm=$ARM host=$(hostname) local=$LOC"; df -h "$LOC" | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "${DL:-0}" = "1" ]; then
  export HF_HUB_CACHE=$LOC/hf HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
  export HF_TOKEN=$(cat /insomnia001/depts/free/users/dp3449/vlm_context/hf/token)
  for try in 1 2 3 4; do
    python -c "from huggingface_hub import snapshot_download; snapshot_download('$VLMCTX_MODEL', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','*.py','*.tiktoken'])" && break
    echo "download retry $try"; sleep 30
  done
  unset HF_TOKEN
fi
export HF_HUB_OFFLINE=1
if [ "$ARM" = "main" ]; then
  export DVK_OUT_W=$LOC/w
  python scale/extract_scale.py --name main --batch-size "${BS:-16}"
  mkdir -p "$H/main"; cp "$LOC/w/scale/$SLUG/main/"scores*.jsonl "$LOC/w/scale/$SLUG/main/meta.json" "$H/main/"
  for v in ${VARIANTS:-noblur}; do
    python scale/readout_scale.py --model-slug "$SLUG" --train "$v" || echo "READOUT FAILED: $v"
    [ -d "$LOC/w/scale/$SLUG/main/readout_$v" ] && cp -r "$LOC/w/scale/$SLUG/main/readout_$v" "$H/main/"
  done
else
  python scale/cot.py --name cot --batch-size "${BS:-16}"
fi
echo "JOB DONE $(date)"
