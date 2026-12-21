"""V1: the GPU checks that must pass before Stages 3, 4 and 5 start, in one job so that they wait in the queue once.

    sbatch --time=01:00:00 internals/slurm/gpu_py.sh -I -B -u internals/scripts/v1_checks.py

1. internals/tests/test_harness.py (the harness was split and extended for V1)
2. v1_run.py --data coco --check 20   the numbered checks of section 8
3. v1_diag.py --check 20              the checks of section 9
Each runs as its own process; the first failure ends the job with an error, so jobs submitted with
--dependency=afterok:<this job> do not start. The rows of 2 and 3 are kept and the shards skip them.
"""
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STEPS = [["internals/tests/test_harness.py"], ["internals/scripts/v1_run.py", "--data", "coco", "--check", "20"], ["internals/scripts/v1_diag.py", "--check", "20"]]

for step in STEPS:
    t = time.time()
    print(f"\n=================== {' '.join(step)}", flush=True)
    code = subprocess.run([sys.executable, "-I", "-B", "-u", *step], cwd=REPO).returncode
    print(f"=================== exit code {code}, {time.time() - t:.0f}s", flush=True)
    if code:
        sys.exit(f"STOP: {' '.join(step)} failed")
print("ALL V1 CHECKS PASS")
