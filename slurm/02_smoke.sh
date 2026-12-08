#!/bin/bash
#SBATCH --job-name=cs-smoke
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Tiny end-to-end test: sanity checks + every experiment on 2 items, into outputs_smoke/<model>/.
# Qwen:  sbatch slurm/02_smoke.sh
# Gemma: sbatch --gres=gpu:2 --mem=96G --export=ALL,CAPSWAY_MODEL=google/gemma-4-31B-it slurm/02_smoke.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1   # model is already cached; compute-node network is flaky
nvidia-smi
python scripts/smoke_check.py
export CAPSWAY_MODEL=${CAPSWAY_MODEL:-Qwen/Qwen3-VL-4B-Instruct}
SLUG=$(echo "${CAPSWAY_MODEL##*/}" | tr '[:upper:]' '[:lower:]')
export CAPSWAY_OUT=$CAPSWAY_SCRATCH/outputs_smoke/$SLUG
for exp in textonly erase occlusion answermap; do
  python scripts/run.py --exp $exp --limit 2
done
python scripts/run.py --exp textonly --limit 2 --wording visible_def,tag
python scripts/run.py --exp erase --limit 2 --wording visible_def,tag
python scripts/analyze.py --out "$CAPSWAY_OUT"
