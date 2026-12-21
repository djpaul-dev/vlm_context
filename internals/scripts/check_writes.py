"""Where a job writes (Rach, 14 December 2026: scratch is read-only for this project).

Prints every folder a job can write to, asserts that none of them lies on scratch, writes and deletes
a 2 MB file in the results folder, and loads the processor from the model cache with the Hub offline.
Run it on a compute node, from the repo root, in the job environment:

    srun -n 1 -A edu -p short --mem=6G --time=00:10:00 bash -c \
        'export SLURM_SUBMIT_DIR=$PWD; source internals/slurm/env.sh; python internals/scripts/check_writes.py'
"""
import os
import socket
import sys
import tempfile
from pathlib import Path

import huggingface_hub.constants as hc
import matplotlib
import torch
import transformers
from transformers.utils import hub as thub

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import harness as H  # noqa: E402
from vlm_context import config  # noqa: E402

scratch = config.SCRATCH.resolve()


def on_scratch(p):
    p = Path(os.path.expanduser(str(p))).resolve()
    return p == scratch or scratch in p.parents


writes = {
    "tables (harness.RESULTS)": H.RESULTS,
    "figures (harness.FIGS)": H.FIGS,
    "summaries (harness.REPORT)": H.REPORT,
    "Slurm logs": REPO / "logs",
    "temporary files (tempfile)": tempfile.gettempdir(),
    "matplotlib config": matplotlib.get_configdir(),
    "matplotlib cache": matplotlib.get_cachedir(),
    "HF_HOME": hc.HF_HOME,
    "HF assets cache": hc.HF_ASSETS_CACHE,
    "HF token path (no token is used)": hc.HF_TOKEN_PATH,
    "HF xet cache": getattr(hc, "HF_XET_CACHE", hc.HF_HOME),
    "transformers modules cache": thub.HF_MODULES_CACHE,
    "torch hub dir": torch.hub.get_dir(),
    "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME", "~/.cache"),
}
reads = {
    "model cache (HF_HUB_CACHE)": hc.HF_HUB_CACHE,
    "conda env": sys.prefix,
    "DJ's data": config.DATA_DIR,
    "DJ's scores": config.OUT_DIR,
}
print(f"node {socket.gethostname()}  python {sys.version.split()[0]}  torch {torch.__version__}  transformers {transformers.__version__}")
print(f"scratch: {scratch}")
print("\nwritten by a job:")
for k, v in writes.items():
    print(f"  {k:36s} {v}   {'ON SCRATCH' if on_scratch(v) else 'not on scratch'}")
print("\nread only:")
for k, v in reads.items():
    print(f"  {k:36s} {v}   {'on scratch' if on_scratch(v) else 'not on scratch'}")
print(f"\nHF_HUB_OFFLINE: {hc.HF_HUB_OFFLINE}   sys.dont_write_bytecode: {sys.dont_write_bytecode}   "
      f"TMPDIR: {os.environ.get('TMPDIR')}   MPLCONFIGDIR: {os.environ.get('MPLCONFIGDIR')}")
bad = [k for k, v in writes.items() if on_scratch(v)]
assert not bad, f"these write to scratch: {bad}"
assert hc.HF_HUB_OFFLINE and sys.dont_write_bytecode
assert not on_scratch(H.RESULTS_ROOT) and all(on_scratch(v) for v in reads.values())

q = H.quota()
print(f"\nquota for {H.RESULTS_ROOT}: {q}")
print(f"free for results: {H.free_gb():.1f} GB (df {__import__('shutil').disk_usage(H.RESULTS_ROOT).free / 1e9:.1f} GB); "
      f"limit {H.MIN_FREE_GB:g} GB")
assert q is not None, "the home quota could not be read on this node"
H.require_free_space()

H.RESULTS.mkdir(parents=True, exist_ok=True)
probe = H.RESULTS / f"probe_{os.getpid()}.bin"
probe.write_bytes(os.urandom(2 * 2**20))
size = probe.stat().st_size
probe.unlink()
assert size == 2 * 2**20 and not probe.exists()
print(f"wrote and deleted a {size / 2**20:.0f} MB file in {H.RESULTS}")

from transformers import AutoProcessor  # noqa: E402
proc = AutoProcessor.from_pretrained(config.MODEL_ID)
print(f"processor loaded offline from the cache: {type(proc).__name__}")
tab = H.RESULTS / "knockout.parquet"
if tab.exists():
    import pandas as pd
    d = pd.read_parquet(tab)
    print(f"{tab}: {len(d)} rows, {d.item.nunique()} items")
print("CHECK WRITES OK")
