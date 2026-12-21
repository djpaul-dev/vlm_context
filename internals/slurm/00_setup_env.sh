#!/bin/bash
#SBATCH --job-name=vi-setup
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# One-time: build the conda env in Rach's scratch (CPU node; never pip-install on the login node).
# Copy of slurm/00_setup_env.sh (DJ). His installs are unpinned, so his versions are whatever was
# newest when he built the env, on or before his first run (6 Dec 2026). This copy reproduces that:
#   - torch / torchvision: the newest builds on the cu128 index (2.11.0 / 0.26.0; unchanged since March);
#   - everything else: the same two pip commands in the same order, with internals/constraints.txt
#     holding each PyPI package at its newest release before the cutoff below.
# Constraints are applied only to packages the torch step did not already install, because DJ's
# second pip command would have left those untouched.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
CUTOFF=2026-12-06T12:00:00   # UTC; must match the header of internals/constraints.txt
mkdir -p "$VLMCTX_SCRATCH/tmp"
export PIP_NO_CACHE_DIR=1    # the group scratch is nearly full: do not keep a second copy of the wheels
if [ ! -d "$VLMCTX_ENV" ]; then
  conda create -y -p "$VLMCTX_ENV" python=3.11
fi
conda activate "$VLMCTX_ENV"
pip install --upgrade pip
# GPU driver on Insomnia is 575 (CUDA <= 12.9): the CUDA 12.8 PyTorch build, not the default CUDA 13.
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
grep -q "before ${CUTOFF}" internals/constraints.txt || { echo "constraints.txt was not built for cutoff $CUTOFF"; exit 1; }
STEP2=$VLMCTX_SCRATCH/tmp/constraints.step2.txt
python - "$STEP2" <<'PY'
import re, subprocess, sys
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()
frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
have = {norm(re.split(r"==| @ ", l)[0]) for l in frz.splitlines() if l.strip()}
lines = open("internals/constraints.txt").read().splitlines()
keep = [l for l in lines if l.startswith("#") or norm(l.split("==")[0]) not in have]
drop = [l for l in lines if l not in keep]
open(sys.argv[1], "w").write("\n".join(keep) + "\n")
print("constraints applied:", [l for l in keep if not l.startswith("#")])
print("constraints skipped (already installed by the torch step):", drop)
PY
pip install -c "$STEP2" -r requirements.txt
pip install -c "$STEP2" pyarrow   # rule 8 of the brief: tables are saved as parquet (not in DJ's requirements)
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'transformers', transformers.__version__)"
pip freeze > internals/env_freeze.txt
python internals/scripts/pypi_asof.py --freeze internals/env_freeze.txt --cutoff "$CUTOFF" --python 3.11 || true
conda clean -a -y >/dev/null 2>&1 || true
du -sh "$VLMCTX_ENV" || true
