#!/bin/bash
#SBATCH --job-name=vi-wait
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --time=11:45:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=200M
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Waits until the scratch fileset has room again, then exits 0 so that a job submitted with
# --dependency=afterok:<this job> can start. It writes nothing to scratch.
# Room = fileset limit less used less the quota in doubt, in MiB, at least NEED on three polls in a row.
# Exits 1 if that has not happened when the time is nearly up.
#   sbatch internals/slurm/wait_for_scratch.sh
set -uo pipefail
NEED=${NEED_MB:-6144}          # Rach's limit is 5 GB; 6 GiB leaves a margin
FILESET=${FILESET:-edu}
ok=0
for n in $(seq 1 345); do      # 345 polls, 2 minutes apart
  f=$(/usr/lpp/mmfs/bin/mmlsquota -j "$FILESET" --block-size M insomnia 2>/dev/null | awk '$2=="FILESET"{print $5-$3-$6}')
  if [ -n "$f" ] && [ "$f" -ge "$NEED" ]; then ok=$((ok + 1)); else ok=0; fi
  if [ $((n % 15)) -eq 1 ] || [ "$ok" -gt 0 ]; then echo "$(date '+%d %b %H:%M') free ${f:-unknown} MiB (need $NEED), polls in a row: $ok"; fi
  if [ "$ok" -ge 3 ]; then echo "scratch has room again"; exit 0; fi
  sleep 120
done
echo "gave up: free ${f:-unknown} MiB"
exit 1
