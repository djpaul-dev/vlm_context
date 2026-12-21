# Sourced by every internals job script: modules, conda env, and where big files go.
# Copy of slurm/env.sh (DJ, commit 8aa2337). Changes: the scratch path is Rach's, and
# PYTHONNOUSERSITE keeps ~/.local packages out of the env.
#
# Since 14 December 2026 scratch is read-only for this project (Rach's decision, LOG.md): the edu
# fileset is full. A job reads the env, the model cache and DJ's data from scratch and writes nothing
# there. Tables go to internals/results/ and figures to internals/report/ (harness.RESULTS_ROOT), logs
# to logs/, all in home; temporary and cache files go to home or to the node's /tmp.
# The env cannot be changed while scratch is full: no pip or conda install in a job.
export VLMCTX_SCRATCH=/insomnia001/depts/edu/users/ryc2126/vlm_context
export VLMCTX_ENV=$VLMCTX_SCRATCH/envs/vlm
export HF_HUB_CACHE=$VLMCTX_SCRATCH/hf/hub   # the model snapshot, read only
export HF_HUB_OFFLINE=1                      # nothing is fetched, so nothing is added to that cache
export HF_HOME=${TMPDIR:-/tmp}/hf_home_$USER # whatever else the HF libraries write goes to the node's /tmp
export PYTHONDONTWRITEBYTECODE=1             # no .pyc files into the env on scratch
export PIP_CACHE_DIR=$VLMCTX_SCRATCH/pip-cache      # used by installs only; none run while scratch is full
export CONDA_PKGS_DIRS=$VLMCTX_SCRATCH/conda-pkgs   # the same
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export USE_HUB_KERNELS=NO   # transformers would fetch optional GPU kernels from the Hub; use built-in PyTorch ops
module load anaconda/2023.09
eval "$(conda shell.bash hook)"
if [ -d "$VLMCTX_ENV" ]; then conda activate "$VLMCTX_ENV"; fi
