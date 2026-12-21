"""V1 Stages 3 to 6 on a GPU: take the next open piece of work until none is left or the job's time is up.

    sbatch --time=00:30:00 internals/slurm/gpu_py.sh -I -B -u internals/scripts/v1_worker.py            (4B)
    sbatch --time=00:30:00 internals/slurm/gpu_py_v1.sh -I -B -u internals/scripts/v1_worker.py         (8B)
    python -I -B internals/scripts/v1_worker.py --status                                                (no GPU)

Why not four fixed shards: the A6000 queue is long and irregular. With small pieces, any number of jobs of any
length can work at the same time, and a job that is stopped loses a few minutes at most.

Pieces, in this order (the order of section 13 of internals/V1_BRIEF.md):
  tests    internals/tests/test_harness.py, as its own process
  parity   8B only: internals/scripts/v1_parity_8b.py (Stage 6, step 4)
  coco     Stage 3: 20 images each, by v1_run.run_unit. Piece 0 is the first 20 present items, with the numbered checks
  diag     Stage 4: 20 images of S400 each, by v1_diag.run_unit (the 8B: part a only). Its checks run on every item
  fsa      Stage 5, 4B only: 8 present items and their partners each

A piece is done when its part file is in internals/results/v1/parts/. A lock file, touched after every image, keeps
two jobs off the same piece; a lock not touched for 15 minutes belongs to a job that died. A failed test or check
writes STOP_<model>.txt with the reason, and every worker of that model ends before its next piece.
v1_run.py --merge and v1_diag.py --merge put the parts together and check that nothing is missing.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
sys.path.insert(0, str(REPO / "internals" / "scripts"))
import base as B  # noqa: E402
import v1_data as V  # noqa: E402
import v1_diag as D  # noqa: E402
import v1_run as R  # noqa: E402
from vlm_context import config  # noqa: E402

SIZE = {"coco": 20, "diag": 20, "fsa": 8}
NEED = {"tests": 420, "parity": 300, "coco": 420, "diag": 420, "fsa": 420}      # seconds a piece may take before one was timed
STALE = 900
JOB = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
SCRIPTS = {"tests": "internals/tests/test_harness.py", "parity": "internals/scripts/v1_parity_8b.py"}


class Piece:
    def __init__(self, kind, k, units, slug):
        self.kind, self.k, self.units, self.slug = kind, k, units, slug
        self.name = f"{kind}{k:03d}" if units else kind
        self.lock = V.PARTS / "locks" / f"{slug}.{self.name}.lock"
        self.time = V.PARTS / "times" / f"{slug}.{self.name}.json"
        stem = {"coco": "coco_core", "fsa": "fsa_core", "diag": "coco_diag"}.get(kind)
        self.part = self.time if stem is None else V.PARTS / f"{stem}_{slug}.p{k:03d}.parquet"

    def done(self):
        return self.part.exists()

    def take(self):
        """True if this job now holds the lock."""
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - self.lock.stat().st_mtime < STALE:
                    return False
                os.rename(self.lock, self.lock.with_suffix(f".dead.{JOB}"))     # only one job can do this
            except FileNotFoundError:
                return False
            return self.take()
        os.write(fd, JOB.encode())
        os.close(fd)
        return True

    def touch(self):
        os.utime(self.lock)

    def release(self):
        self.lock.unlink(missing_ok=True)


def pieces(slug):
    cut = lambda kind, units: [Piece(kind, k, units[i:i + SIZE[kind]], slug) for k, i in enumerate(range(0, len(units), SIZE[kind]))]  # noqa: E731
    coco = V.load("coco")
    data, out = {"coco": coco, "diag": coco}, [Piece("tests", 0, [], slug)]
    if "8b" in slug:
        out.append(Piece("parity", 0, [], slug))
    out += cut("coco", coco.units) + cut("diag", V.s400(coco))
    if "4b" in slug:
        data["fsa"] = V.load("fsa")
        out += cut("fsa", data["fsa"].units)
    return data, out


def end_time():
    """When Slurm will stop this job, in seconds since 1970."""
    if os.environ.get("SLURM_JOB_END_TIME", "").isdigit():
        return int(os.environ["SLURM_JOB_END_TIME"])
    try:
        out = subprocess.run(["squeue", "-h", "-j", JOB, "-o", "%e"], capture_output=True, text=True, timeout=30).stdout.strip()
        return time.mktime(time.strptime(out, "%Y-%m-%dT%H:%M:%S"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return float("inf")


class Worker:
    def __init__(self, slug, data):
        self.slug, self.data, self.h = slug, data, None
        self.stop = V.PARTS / f"STOP_{slug}.txt"
        self.parts = "abcd" if "4b" in slug else "a"

    def load(self):
        if self.h is not None:
            return
        import torch
        import transformers
        import harness as H
        t = time.time()
        torch.manual_seed(config.SEED)
        self.torch, self.H, self.h = torch, H, H.load()
        print(f"torch {torch.__version__} transformers {transformers.__version__} model={config.MODEL_ID} "
              f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} attention: language model "
              f"{self.h.lm.config._attn_implementation}, vision tower {self.h.core.visual.config._attn_implementation}; "
              f"{self.h.n_layers} layers x {self.h.n_heads} heads; loaded in {time.time() - t:.0f}s", flush=True)

    def run(self, p):
        """Do one piece. Returns the number of passes."""
        if p.kind in SCRIPTS:
            code = subprocess.run([sys.executable, "-I", "-B", "-u", SCRIPTS[p.kind]], cwd=REPO).returncode
            assert code == 0, f"CHECK FAILED: {SCRIPTS[p.kind]} ended with code {code}"
            return 0
        self.load()
        ds = self.data[p.kind]
        r0, d0 = R.N["passes"], D.N["passes"]
        rows, att = [], []
        checks = R.Checks(self.torch) if p.kind == "coco" and p.k == 0 else None
        worst = D.Worst()
        with self.torch.inference_mode():
            if p.kind == "diag" and p.k == 0 and "b" in self.parts:
                D.donor_gap(self.h, ds, p.units[:5])
            for it, partner in p.units:
                if p.kind == "diag":
                    a, b = D.run_unit(self.h, self.H, self.torch, ds, it, self.parts, worst)
                    rows, att = rows + a, att + b
                else:
                    rows += R.run_unit(self.h, self.H, ds, it, partner, check=checks)
                p.touch()
        if checks:
            checks.report(rows)
        if p.kind == "diag":
            if p.k == 0:
                worst.report()
            if att:
                D.write(D.att_frame(att), V.PARTS / f"coco_attn_{self.slug}.p{p.k:03d}.parquet")
            D.write(pd.DataFrame(rows, columns=D.COLS), p.part)
        else:
            R.save(rows, p.part)
        return R.N["passes"] - r0 + D.N["passes"] - d0

    def work(self, todo):
        end, took, n_done, t0 = end_time(), {}, 0, time.time()
        print(f"job {JOB} on {os.uname().nodename}, model {self.slug}, {(end - t0) / 60:.0f} minutes left, {sum(not p.done() for p in todo)} of {len(todo)} pieces open", flush=True)
        for p in todo:
            if self.stop.exists():
                sys.exit(f"STOP: {self.stop.read_text()[:2000]}")
            if p.done():
                continue
            if end - time.time() < took.get(p.kind, NEED[p.kind]) + (90 if self.h is None else 0):
                print(f"not enough time left for {p.name}", flush=True)
                break
            if not p.take():
                continue
            try:
                if p.done():                  # finished between the two looks
                    continue
                B.require_free_space()
                t = time.time()
                n = self.run(p)
                dt = time.time() - t
                p.time.write_text(json.dumps(dict(piece=p.name, model=self.slug, seconds=round(dt, 1), passes=n, images=len(p.units), job=JOB, node=os.uname().nodename,
                                                  ended=time.strftime("%F %T"))) + "\n")
                took[p.kind], n_done = 1.4 * dt, n_done + 1
                print(f"  {p.name}: {len(p.units)} images, {n} passes, {dt:.0f}s" + (f", {n / dt:.1f} per second" if n else ""), flush=True)
            except AssertionError:
                self.stop.write_text(f"{time.strftime('%F %T')} job {JOB}, piece {p.name}\n{traceback.format_exc()}")
                raise
            finally:
                p.release()
        print(f"{n_done} pieces in {(time.time() - t0) / 60:.1f} min")


def status(slug, todo):
    rows = []
    for kind in dict.fromkeys(p.kind for p in todo):
        ps = [p for p in todo if p.kind == kind]
        t = [json.loads(p.time.read_text()) for p in ps if p.time.exists()]
        rows.append([kind, len(ps), sum(p.done() for p in ps), sum(p.lock.exists() for p in ps), round(sum(x["seconds"] for x in t) / 3600, 2), sum(x["passes"] for x in t)])
    print(f"{slug}\n" + pd.DataFrame(rows, columns=["piece", "all", "done", "locked", "gpu_hours", "passes"]).to_string(index=False))
    stop = V.PARTS / f"STOP_{slug}.txt"
    if stop.exists():
        print(stop.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    slug = V.slug()
    data, todo = pieces(slug)
    for d in ("locks", "times"):
        (V.PARTS / d).mkdir(parents=True, exist_ok=True)
    if args.status:
        return status(slug, todo)
    for kind, ds in data.items():
        ds.read_ahead([u for p in todo if p.kind == kind and not p.done() for u in p.units][:400])
    Worker(slug, data).work(todo)
    status(slug, todo)
    print("V1 WORKER OK")


if __name__ == "__main__":
    main()
