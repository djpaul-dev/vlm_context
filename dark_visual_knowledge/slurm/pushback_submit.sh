#!/bin/bash
# Submit the push-back experiment for one model. Run on the login node from dark_visual_knowledge/:
#   bash slurm/pushback_submit.sh <hf id> smoke                 # first: all stages on a few cases, one job
#   bash slurm/pushback_submit.sh <hf id> [stage ...]           # then: all stages, or only the named ones
# Stages: means check ablate gate attr swap blocks heads final report. Each stage waits for the ones before it, and a
# failed stage stops the later ones. To continue, name the stages that are left: finished cases are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:?usage: bash slurm/pushback_submit.sh <hf id> [stage ...]}; shift
STAGES=" ${*:-means check ablate gate attr swap blocks heads final report} "
for s in $STAGES; do
  case $s in smoke|means|check|ablate|gate|attr|swap|blocks|heads|final|report) ;; *) echo "unknown stage: $s"; exit 2 ;; esac
done
VARS=ALL,VLMCTX_MODEL=$M,DVK_ATTN=eager
BS=8; T=05:00:00
case $M in
  google/gemma-4-12B-it|google/gemma-4-E4B-it|Qwen/Qwen3-VL-8B-Instruct|Qwen/Qwen3-VL-4B-Instruct) ;;
  OpenGVLab/InternVL3-8B-hf)  # long image sequences: smaller batches; weights are in the home cache
    BS=4; T=10:00:00; VARS=$VARS,HF_HUB_CACHE=$PWD/runs/hf_hub ;;
  *) echo "model not supported: $M"; exit 2 ;;
esac
NAME=pushback-$(basename "$M" | tr '[:upper:]' '[:lower:]')
DEP=""     # job ids that the next stage waits for, as :id:id

submit() {  # submit <stage name> <time> <memory> <wrapper> <script and args>; prints the job id
  local opts=(--parsable --job-name="$NAME-$1" --time="$2" --mem="$3" --export="$VARS"); shift 3
  if [ -n "$DEP" ]; then opts+=("--dependency=afterok$DEP" "--kill-on-invalid-dep=yes"); fi
  sbatch "${opts[@]}" "$@" | cut -d';' -f1
}
want() { [[ "$STAGES" == *" $1 "* ]]; }
gpu() { local st=$1 t=$2; shift 2; submit "$st" "$t" 48G slurm/gpu_py.sh "$@" --batch-size $BS; }
cpu() { local st=$1; shift; submit "$st" 00:30:00 16G slurm/cpu_py.sh "$@"; }

if want smoke; then J=$(gpu smoke 02:00:00 scripts/pushback_smoke.py); echo "smoke $J"; DEP=:$J; fi
if want means; then J=$(gpu means 01:00:00 scripts/pushback_ablate.py --stage means); echo "means $J"; DEP=:$J; fi
if want check; then J=$(gpu check 01:00:00 scripts/pushback_ablate.py --stage check); echo "check $J"; DEP=:$J; fi
if want ablate; then
  J1=$(gpu ablate-val $T scripts/pushback_ablate.py --stage ablate --split val)
  J2=$(gpu ablate-test $T scripts/pushback_ablate.py --stage ablate --split test)
  echo "ablate $J1 $J2"; DEP=:$J1:$J2
fi
if want gate; then J=$(cpu gate scripts/analyze_pushback.py --stage gate); echo "gate $J"; DEP=:$J; fi
GATE=$DEP; ENDS=""     # two chains start here: units (attr, swap) and paths (blocks, heads, final)
if want attr; then J=$(gpu attr $T scripts/neuron_attr.py --stage attr); echo "attr $J"; DEP=:$J; fi
if want swap; then J=$(gpu swap $T scripts/neuron_attr.py --stage swap); echo "swap $J"; DEP=:$J; fi
if [ "$DEP" != "$GATE" ]; then ENDS=$DEP; fi
DEP=$GATE
for s in blocks heads final; do
  if want $s; then J=$(gpu $s $T scripts/path_patch.py --stage $s); echo "$s $J"; DEP=:$J; fi
done
if [ "$DEP" != "$GATE" ]; then ENDS=$ENDS$DEP; fi
DEP=${ENDS:-$GATE}
if want report; then J=$(cpu report scripts/analyze_pushback.py --stage report); echo "report $J"; fi
