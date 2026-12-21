#!/bin/bash
# Which transformers release DJ's env holds is not recorded in his repo. This script fetches the
# releases it could be (uploaded between 24 Nov and 11 Dec 2026) and reports which of the files that
# the Qwen3-VL scorer path touches differ between them. Run on a compute node, from the repo root:
#   srun -n 1 --account=edu --partition=short --time=00:20:00 --mem=4G bash internals/scripts/tf_source_diff.sh
# Sources are kept under $VLMCTX_SCRATCH/tmp/tf_src/<version>/ so they can be read afterwards.
set -euo pipefail
source internals/slurm/env.sh
VERSIONS="5.24.1 5.25.0 5.25.1 5.26.0 5.27.0 5.27.1"
D=$VLMCTX_SCRATCH/tmp/tf_src
mkdir -p "$D/wheels"
for v in $VERSIONS; do
  if [ ! -d "$D/$v/transformers" ]; then
    pip download --no-deps --no-cache-dir -q -d "$D/wheels" "transformers==$v"
    unzip -q -o "$D/wheels/transformers-$v-py3-none-any.whl" -d "$D/$v"
  fi
done
rm -rf "$D/wheels"
# Files on the scorer's path: everything outside models/, plus the Qwen model folders and auto classes.
keep() { grep -v "/models/" ; }
qwen() { grep -E "/models/(qwen3_vl|qwen2_vl|qwen2|qwen3|auto)/" || true; }
prev=""
for v in $VERSIONS; do
  if [ -n "$prev" ]; then
    echo "=================== $prev -> $v"
    all=$(diff -rq "$D/$prev/transformers" "$D/$v/transformers" | grep -v "\.pyc" || true)
    echo "files that differ in total: $(echo "$all" | grep -c . || true)"
    echo "--- Qwen model folders and auto classes:"
    echo "$all" | qwen | sed "s#$D/##g"
    echo "--- outside models/ (shared code):"
    echo "$all" | keep | sed "s#$D/##g"
  fi
  prev=$v
done
echo "=================== line counts of change, 5.26.0 against each other release, for the files that matter most"
for f in models/qwen3_vl/modeling_qwen3_vl.py models/qwen3_vl/processing_qwen3_vl.py models/qwen3_vl/configuration_qwen3_vl.py \
         models/qwen2_vl/image_processing_qwen2_vl.py models/qwen2_vl/image_processing_qwen2_vl_fast.py \
         models/qwen2_vl/image_processing_pil_qwen2_vl.py masking_utils.py modeling_utils.py image_transforms.py \
         image_processing_utils.py image_processing_utils_fast.py image_processing_backends.py processing_utils.py \
         utils/chat_template_utils.py integrations/sdpa_attention.py integrations/eager_paged.py modeling_layers.py; do
  line="$f:"
  for v in $VERSIONS; do
    [ "$v" = 5.26.0 ] && continue
    if [ -f "$D/5.26.0/transformers/$f" ] && [ -f "$D/$v/transformers/$f" ]; then
      n=$(diff "$D/$v/transformers/$f" "$D/5.26.0/transformers/$f" | grep -c '^[<>]' || true)
    else
      n="absent"
    fi
    line="$line  $v=$n"
  done
  echo "$line"
done
