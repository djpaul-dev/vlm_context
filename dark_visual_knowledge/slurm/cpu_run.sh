#!/bin/bash
# one-shot CPU analysis through srun: [MEM=48G TIME=01:00:00] bash slurm/cpu_run.sh <model id> "scripts/x.py args"
M=$1; shift
cd "$(dirname "$0")/.."
srun -A edu -p short -n 1 -t ${TIME:-00:30:00} --mem=${MEM:-24G} -c 4 bash -c "source ../slurm/env.sh; export PYTHONPATH=src:scripts:../src DVK_OUT=/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs VLMCTX_MODEL=$M; python $*" 2>&1 | grep -v -i 'warn'
