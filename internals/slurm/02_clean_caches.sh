#!/bin/bash
#SBATCH --job-name=vi-clean
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Empty the conda and pip caches of this project and report free space.
#   sbatch internals/slurm/02_clean_caches.sh
# env.sh points both caches at Rach's scratch (CONDA_PKGS_DIRS, PIP_CACHE_DIR), so nothing
# outside $VLMCTX_SCRATCH is touched. The env itself is not changed.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
echo "CONDA_PKGS_DIRS=$CONDA_PKGS_DIRS PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "=== before"
df -h "$VLMCTX_SCRATCH" /insomnia001 | sed 's/^/  /'
du -sh "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" 2>&1 | sed 's/^/  /'
echo "=== conda clean -a (dry run)"
conda clean -a --dry-run 2>&1 | tail -20
echo "=== conda clean -a"
conda clean -a -y 2>&1 | tail -20
echo "=== pip cache purge"
pip cache info 2>&1 | head -12
pip cache purge 2>&1 | tail -5
echo "=== after"
du -sh "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" 2>&1 | sed 's/^/  /'
du -sh "$VLMCTX_SCRATCH"/* 2>&1 | sed 's/^/  /'
du -sh "$VLMCTX_SCRATCH" | sed 's/^/  /'
df -h "$VLMCTX_SCRATCH" /insomnia001 | sed 's/^/  /'
df -B1 "$VLMCTX_SCRATCH" | tail -1 | awk '{printf "  free on the scratch filesystem: %.1f GB\n", $4/1e9}'
python - <<'EOF'
import os, shutil
for p in (os.environ["VLMCTX_SCRATCH"], os.path.expanduser("~")):
    u = shutil.disk_usage(p)
    print(f"  shutil.disk_usage({p}): free {u.free / 1e9:.1f} GB of {u.total / 1e12:.1f} TB")
EOF
