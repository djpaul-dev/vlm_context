#!/bin/bash
#SBATCH --job-name=v1-coco
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# V1 Stage 2: download COCO val2017 (images, instance boxes, captions) to ~/vlm_context_data/coco.
#   sbatch internals/slurm/03_coco_download.sh
# Modelled on 01_download.sh: CPU node with internet, plain HTTP with retries and resume.
# Each archive goes into its own new folder and is read as data only (python -I, standard library).
# Keeps the 5,000 JPEGs and the two JSON files the brief names; the zips are deleted at the end.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source internals/slurm/env.sh
DEST=$HOME/vlm_context_data/coco
mkdir -p "$DEST"
python -B internals/scripts/v1_free_space.py 8
fetch() {   # url, folder: resumes a partial file, 8 tries
  mkdir -p "$2"
  for try in 1 2 3 4 5 6 7 8; do
    if curl -fsS -C - --connect-timeout 30 --speed-limit 1000 --speed-time 60 -o "$2/$(basename "$1")" "$1"; then return 0; fi
    echo "retry $try for $1"; sleep $((15 * try))
  done
  echo "could not download $1"; return 1
}
[ -f "$DEST/.images_ok" ] || fetch http://images.cocodataset.org/zips/val2017.zip "$DEST/zip_images"
[ -f "$DEST/.annotations_ok" ] || fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip "$DEST/zip_annotations"
python -I -B -u internals/scripts/v1_coco_unpack.py "$DEST"
python -B internals/scripts/v1_free_space.py 8
