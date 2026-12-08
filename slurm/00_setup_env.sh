#!/bin/bash
#SBATCH --job-name=cs-setup
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# One-time: create the conda env in scratch (CPU node; never pip-install on the login node).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
if [ ! -d "$CAPSWAY_ENV" ]; then
  conda create -y -p "$CAPSWAY_ENV" python=3.11
fi
conda activate "$CAPSWAY_ENV"
pip install --upgrade pip
# GPU driver on Insomnia is 575 (CUDA <= 12.9): pin the CUDA 12.8 PyTorch build, not the default CUDA 13.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'transformers', transformers.__version__)"
