# Sourced by every job script: modules, conda env, and where big files go.
export CAPSWAY_SCRATCH=/insomnia001/depts/free/users/dp3449/caption-sway
export CAPSWAY_ENV=$CAPSWAY_SCRATCH/envs/vlm
export HF_HOME=$CAPSWAY_SCRATCH/hf            # model + dataset cache (not in home/git)
export PIP_CACHE_DIR=$CAPSWAY_SCRATCH/pip-cache
export CONDA_PKGS_DIRS=$CAPSWAY_SCRATCH/conda-pkgs   # shared anaconda cache is read-only
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export USE_HUB_KERNELS=NO   # transformers would fetch optional GPU kernels from the Hub; use built-in PyTorch ops
module load anaconda/2023.09
eval "$(conda shell.bash hook)"
if [ -d "$CAPSWAY_ENV" ]; then conda activate "$CAPSWAY_ENV"; fi
