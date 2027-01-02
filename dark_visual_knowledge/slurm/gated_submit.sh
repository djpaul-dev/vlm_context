#!/bin/bash
# Submit all jobs of the gated steering experiment for one model. Run on the login node from dark_visual_knowledge/:
#   bash slurm/gated_submit.sh <hf id> [learn|check|val|select|test|fresh|pope|analyze ...]
# Without stage names it submits all stages. Each stage waits for the ones before it, so a failed stage stops
# the later ones. To continue after a failure, name the stages that are left: the GPU runs skip finished units.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:?usage: bash slurm/gated_submit.sh <hf id> [stage ...]}; shift
STAGES=" ${*:-learn check val select test fresh pope analyze} "
for s in $STAGES; do
  case $s in learn|check|val|select|test|fresh|pope|analyze) ;; *) echo "unknown stage: $s"; exit 2 ;; esac
done
VARS=ALL,VLMCTX_MODEL=$M,DVK_ATTN=eager
BS=8; T_VAL=04:00:00; T_FRESH=05:00:00
case $M in
  Qwen/Qwen3-VL-8B-Instruct|Qwen/Qwen3-VL-4B-Instruct|google/gemma-4-E4B-it) ;;
  OpenGVLab/InternVL3-8B-hf)  # long image sequences: smaller batches; weights are in the home cache
    BS=4; T_VAL=08:00:00; T_FRESH=10:00:00; VARS=$VARS,HF_HUB_CACHE=$PWD/runs/hf_hub ;;
  *) echo "model not supported: $M"; exit 2 ;;
esac
NAME=gated-$(basename "$M" | tr '[:upper:]' '[:lower:]')
DEP=""     # job ids that the next stage waits for, as :id:id

submit() {  # submit <stage name> <sbatch options> -- <wrapper> <script and args>; prints the job id
  local stage=$1; shift
  local opts=()
  while [ "$1" != "--" ]; do opts+=("$1"); shift; done
  shift
  if [ -n "$DEP" ]; then opts+=("--dependency=afterok$DEP" "--kill-on-invalid-dep=yes"); fi
  sbatch --parsable --job-name="$NAME-$stage" --export="$VARS" "${opts[@]}" "$@" | cut -d';' -f1
}
want() { [[ "$STAGES" == *" $1 "* ]]; }
gpu() { local st=$1 t=$2; shift 2; submit "$st" --time="$t" --mem=48G -- slurm/gpu_py.sh "$@"; }
cpu() { local st=$1; shift; submit "$st" --time=00:30:00 -- slurm/cpu_py.sh "$@"; }

if want learn; then J=$(gpu learn 01:30:00 scripts/gate_learn.py --batch-size $BS); echo "learn $J"; DEP=:$J; fi
if want check; then J=$(gpu check 01:00:00 scripts/steer_gated.py --check --batch-size $BS); echo "check $J"; DEP=:$J; fi
if want val; then
  J1=$(gpu val0 $T_VAL scripts/steer_gated.py --data val --batch-size $BS --nshards 2 --shard 0)
  J2=$(gpu val1 $T_VAL scripts/steer_gated.py --data val --batch-size $BS --nshards 2 --shard 1)
  echo "val $J1 $J2"; DEP=:$J1:$J2
fi
if want select; then J=$(cpu select scripts/gate_select.py); echo "select $J"; DEP=:$J; fi
FROZEN=$DEP
RUNS=no; if want test || want pope || want fresh; then RUNS=yes; fi   # "analyze" alone means all three
for d in test pope fresh; do   # these three do not wait for each other; each analysis waits for its own run
  DEP=$FROZEN
  if want $d; then
    if [ $d = fresh ]; then
      IDS=""
      for i in 0 1 2; do
        J=$(gpu fresh$i $T_FRESH scripts/steer_gated.py --data fresh --batch-size $BS --nshards 3 --shard $i); IDS=$IDS:$J
      done
      DEP=$IDS
    else
      J=$(gpu $d $T_VAL scripts/steer_gated.py --data $d --batch-size $BS); DEP=:$J
    fi
    echo "$d ${DEP#:}"
  fi
  if want analyze && { want $d || [ $RUNS = no ]; }; then J=$(cpu analyze-$d scripts/analyze_gated.py --data $d); echo "analyze $d $J"; fi
done
