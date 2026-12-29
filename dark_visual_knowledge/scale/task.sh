#!/bin/bash
# One task of the scaled run, executed inside a GPU worker job (scale/worker.py). Usage: scale/task.sh <task>
set -euo pipefail
T=$1
LOC=${TMPDIR:-/local/dvk_$SLURM_JOB_ID}/task_$T
mkdir -p "$LOC"
trap 'rm -rf "$LOC"' EXIT
VARS4="noblur noblur350 mixed350 noblur_verified"
case $T in
  m4b) M=Qwen/Qwen3-VL-4B-Instruct; ARM=main; BS=16; VARIANTS=$VARS4; DL=0 ;;
  m8b) M=Qwen/Qwen3-VL-8B-Instruct; ARM=main; BS=16; VARIANTS=$VARS4; DL=0 ;;
  m25) M=Qwen/Qwen2.5-VL-7B-Instruct; ARM=main; BS=12; VARIANTS=noblur; DL=1 ;;
  m2)  M=Qwen/Qwen2-VL-7B-Instruct; ARM=main; BS=12; VARIANTS=noblur; DL=1 ;;
  c4b) M=Qwen/Qwen3-VL-4B-Instruct; ARM=cot; BS=16; DL=0 ;;
  c8b) M=Qwen/Qwen3-VL-8B-Instruct; ARM=cot; BS=16; DL=0 ;;
  cr4b) M=Qwen/Qwen3-VL-4B-Instruct; ARM=cotread_sizes; BS=16; VARIANTS="noblur_n700 noblur_n1400 noblur_n2800"; DL=0 ;;
  cr8b) M=Qwen/Qwen3-VL-8B-Instruct; ARM=cotread; DL=0 ;;
  g12) M=google/gemma-4-12B-it; ARM=main; BS=8; VARIANTS="noblur noblur350 mixed350"; DL=0; ATTN=eager ;;
  ge4) M=google/gemma-4-E4B-it; ARM=main; BS=12; VARIANTS="noblur noblur350 mixed350"; DL=0; ATTN=eager ;;
  iv8) M=OpenGVLab/InternVL3-8B-hf; ARM=main; BS=12; VARIANTS="noblur noblur350 mixed350"; DL=0; HFC=home ;;
  q25s) M=Qwen/Qwen2.5-VL-3B-Instruct; ARM=main; BS=16; VARIANTS=noblur; DL=1 ;;
  *) echo "unknown task $T"; exit 2 ;;
esac
export VLMCTX_MODEL=$M
[ -n "${ATTN:-}" ] && export DVK_ATTN=$ATTN   # Gemma-4: eager attention (SDPA gives broken answer slots, RESULTS section 1)
[ "${HFC:-}" = "home" ] && export HF_HUB_CACHE=$SLURM_SUBMIT_DIR/runs/hf_hub
SLUG=$(basename "$M" | tr '[:upper:]' '[:lower:]')
H=$SLURM_SUBMIT_DIR/runs/scale/$SLUG
echo "== task $T model=$M arm=$ARM host=$(hostname) local=$LOC $(date)"
if [ "$DL" = "1" ]; then
  export HF_HUB_CACHE=$LOC/hf HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_OFFLINE=0
  export HF_TOKEN=$(cat /insomnia001/depts/free/users/dp3449/vlm_context/hf/token)
  for try in 1 2 3 4; do
    python -c "from huggingface_hub import snapshot_download; snapshot_download('$M', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','*.py','*.tiktoken'])" && break
    echo "download retry $try"; sleep 30
  done
  unset HF_TOKEN
fi
export HF_HUB_OFFLINE=1
case $ARM in
  main)
    export DVK_OUT_W=$LOC/w
    python scale/extract_scale.py --name main --batch-size "$BS"
    mkdir -p "$H/main"; cp "$LOC/w/scale/$SLUG/main/"scores*.jsonl "$LOC/w/scale/$SLUG/main/meta.json" "$H/main/"
    for v in $VARIANTS; do
      python scale/readout_scale.py --model-slug "$SLUG" --train "$v" || echo "READOUT FAILED: $v"
      [ -d "$LOC/w/scale/$SLUG/main/readout_$v" ] && cp -r "$LOC/w/scale/$SLUG/main/readout_$v" "$H/main/"
    done
    [ -f "$H/main/readout_noblur/summary.json" ] ;;
  cot)
    python scale/cot.py --name cot --batch-size "$BS" ;;
  cotread)
    python scale/cot_readout.py --model-slug "$SLUG" ;;
  cotread_sizes)  # CoT readout, then (added 05:20) the 4B training-size control: re-extract on local disk, size variants only
    python scale/cot_readout.py --model-slug "$SLUG" || echo "COT READOUT FAILED"
    export DVK_OUT_W=$LOC/w
    python scale/extract_scale.py --name main --batch-size "$BS"
    for v in $VARIANTS; do
      python scale/readout_scale.py --model-slug "$SLUG" --train "$v" || echo "READOUT FAILED: $v"
      [ -d "$LOC/w/scale/$SLUG/main/readout_$v" ] && cp -r "$LOC/w/scale/$SLUG/main/readout_$v" "$H/main/"
    done
    [ -f "$H/cot/readout/summary.json" ] ;;
esac
echo "== task $T done $(date)"
