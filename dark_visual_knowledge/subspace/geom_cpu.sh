#!/bin/bash
#SBATCH --job-name=dvk-geom
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/insomnia001/home/dp3449/vlm_context/dark_visual_knowledge/logs/%x-%j.out
#SBATCH --error=/insomnia001/home/dp3449/vlm_context/dark_visual_knowledge/logs/%x-%j.err
set -euo pipefail
cd /insomnia001/home/dp3449/vlm_context/dark_visual_knowledge
module load anaconda/2023.09
eval "$(conda shell.bash hook)"
conda activate /insomnia001/depts/free/users/dp3449/vlm_context/envs/vlm
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
python -B -u subspace/geometry.py "$@"
