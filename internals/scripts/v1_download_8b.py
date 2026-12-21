"""V1 Stage 6 steps 1 and 4: download Qwen3-VL-8B-Instruct at DJ's pinned revision, and DJ's published
8B scores for the parity check. Run by internals/slurm/04_download_8b.sh.

The revision is read from dark_visual_knowledge/configs/run.json of djpaul-dev/vlm_context on GitHub. If
that file cannot be read, the current revision is taken and its hash is recorded. The model cache is
~/vlm_context_data/hf/hub; refs/main is pointed at the downloaded revision so that offline loading by
name finds it. DJ's scores come from his Hugging Face dataset at the commit R0 used.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness as H  # noqa: E402

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
RUN_JSON = "https://raw.githubusercontent.com/djpaul-dev/vlm_context/main/dark_visual_knowledge/configs/run.json"
DATASET, DATASET_SHA = "DJPAUL25/vlm_context", "330c072e867600c5cab217380d50082fe550ece8"
ROOT = Path.home() / "vlm_context_data"
cache = Path(os.environ["HF_HUB_CACHE"])
assert cache == ROOT / "hf" / "hub", cache


def retry(fn, what, tries=20):
    for a in range(tries):
        try:
            return fn()
        except Exception as e:  # compute-node DNS is flaky; downloads resume
            print(f"retry {a + 1} {what}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(min(300, 20 * (a + 1)))
    raise SystemExit(f"{what} failed")


print(f"free in home: {H.require_free_space(30):.1f} GB (the brief asks for 30 GB before this download)", flush=True)
api = HfApi()
try:
    cfg = json.loads(retry(lambda: urllib.request.urlopen(RUN_JSON, timeout=60).read(), "DJ's run.json", tries=5))
    rev, source = cfg["models"][MODEL]["revision"], RUN_JSON
except (SystemExit, KeyError, ValueError) as e:
    rev, source = retry(lambda: api.model_info(MODEL), "model_info").sha, f"current revision (DJ's file was not readable: {e})"
info = retry(lambda: api.model_info(MODEL, revision=rev, files_metadata=True), "model_info")
assert info.sha == rev, (info.sha, rev)
files = {s.rfilename: s.size for s in info.siblings}
print(f"{MODEL} at {rev}, from {source}: {len(files)} files, {sum(v or 0 for v in files.values()) / 1e9:.2f} GB", flush=True)
path = Path(retry(lambda: snapshot_download(MODEL, revision=rev, max_workers=2), "8B download"))
assert path.name == rev, path
bad = [f for f, n in files.items() if not (path / f).exists() or (n is not None and (path / f).stat().st_size != n)]
assert not bad, f"missing or wrong size: {bad}"
ref = path.parents[1] / "refs" / "main"
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(rev)

want = [f"outputs/qwen3-vl-8b-instruct/{n}" for n in ("erase.shard0.jsonl", "erase.shard1.jsonl", "textonly.jsonl")]
retry(lambda: snapshot_download(DATASET, repo_type="dataset", revision=DATASET_SHA, local_dir=str(ROOT / "dj"), allow_patterns=want), "DJ's 8B scores")
for f in want:
    p = ROOT / "dj" / f
    rows = [json.loads(line) for line in p.open()]
    print(f"{f}: {p.stat().st_size} bytes, {len(rows)} rows, captions {sorted({r['cond'] for r in rows})}, variants {sorted({r.get('variant') for r in rows})}")
man = dict(model=MODEL, revision=rev, revision_source=source, files=files, dj_scores=want, dj_dataset=DATASET, dj_dataset_sha=DATASET_SHA,
           done=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
(ROOT / "hf" / "manifest_8b.json").write_text(json.dumps(man, indent=1) + "\n")
print(f"free in home: {H.free_gb():.1f} GB")
print("8B DOWNLOAD OK")
