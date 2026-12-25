"""GPU worker: claim scaled-run tasks in priority order and run them until none is left (scale/task.sh).

Claims are directories runs/scale/tasks/<task>.lock holding the owner's Slurm job id; a lock whose job is
no longer in the queue is stale and is reclaimed. <task>.done / <task>.failed mark the outcome.
A task with dependencies waits until they are done (or failed: then it is skipped as failed).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parents[1]
TD = D / "runs" / "scale" / "tasks"
TASKS = ["m4b", "c4b", "cr4b", "m8b", "m25", "m2", "c8b", "cr8b", "g12", "ge4", "iv8", "q25s"]  # round 2 (12-24 pm): g12..q25s
DEPS = {"cr4b": ["m4b", "c4b"], "cr8b": ["m8b", "c8b"]}
JOB = os.environ.get("SLURM_JOB_ID", "local")


def state(t):
    if (TD / f"{t}.done").exists():
        return "done"
    if (TD / f"{t}.failed").exists():
        return "failed"
    lk = TD / f"{t}.lock"
    if lk.exists():
        owner = (lk / "job").read_text().strip() if (lk / "job").exists() else ""
        alive = owner and subprocess.run(["squeue", "-h", "-j", owner], capture_output=True, text=True).stdout.strip()
        if alive and owner != JOB:  # own lock after a requeue = stale
            return "running"
        subprocess.run(["rm", "-rf", str(lk)])  # stale: owner job is gone
    return "todo"


def claim(t):
    try:
        (TD / f"{t}.lock").mkdir()
    except FileExistsError:
        return False
    (TD / f"{t}.lock" / "job").write_text(JOB)
    return True


def main():
    TD.mkdir(parents=True, exist_ok=True)
    while True:
        st = {t: state(t) for t in TASKS}
        todo = [t for t in TASKS if st[t] == "todo"]
        if not todo:
            print("no tasks left", st, flush=True)
            return
        ready = [t for t in todo if all(st.get(d) in ("done", "failed") for d in DEPS.get(t, []))]
        picked = None
        for t in ready:
            if claim(t):
                picked = t
                break
        if picked is None:
            print("waiting for dependencies", st, flush=True)
            time.sleep(120)
            continue
        if any(st.get(d) == "failed" for d in DEPS.get(picked, [])):
            (TD / f"{picked}.failed").write_text("dependency failed\n")
            continue
        t0 = time.time()
        r = subprocess.run(["bash", "scale/task.sh", picked])
        (TD / (f"{picked}.done" if r.returncode == 0 else f"{picked}.failed")).write_text(f"job {JOB} rc {r.returncode} {time.time() - t0:.0f}s\n")
        subprocess.run(["rm", "-rf", str(TD / f"{picked}.lock")])
        print(f"task {picked} rc={r.returncode} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
