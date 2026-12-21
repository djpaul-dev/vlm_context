"""R0 step 4: download DJ's data, his Qwen3-VL-4B scores, the inpainted images and the model
(brief section 6). Needs internet, so it runs through internals/slurm/01_download.sh, not gpu_py.sh.

Never runs scripts/prepare_data.py and never rebuilds items.jsonl. The dataset is fetched at one
fixed commit, which is written with the file list to $VLMCTX_SCRATCH/internals/download_manifest.json.
"""
import fnmatch
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

S = Path(os.environ["VLMCTX_SCRATCH"])
DATASET, MODEL = "DJPAUL25/vlm_context", "Qwen/Qwen3-VL-4B-Instruct"
PATTERNS = ["data/*", "outputs/qwen3-vl-4b-instruct/*", "inpaint/*"]


def retry(fn, what, tries=30):
    for a in range(tries):
        try:
            return fn()
        except Exception as e:  # compute-node DNS is flaky; downloads resume
            print(f"retry {a + 1} {what}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(min(300, 20 * (a + 1)))
    raise SystemExit(f"{what} failed")


api = HfApi()
ds = retry(lambda: api.dataset_info(DATASET, files_metadata=True), "dataset_info")
md = retry(lambda: api.model_info(MODEL, files_metadata=True), "model_info")
print(f"dataset {DATASET} sha={ds.sha} last_modified={ds.last_modified}", flush=True)
print(f"model   {MODEL} sha={md.sha} last_modified={md.last_modified}", flush=True)
commits = {}
for name, kw in ((DATASET, dict(repo_type="dataset")), (MODEL, {})):
    try:
        cs = api.list_repo_commits(name, **kw)
        commits[name] = [dict(sha=c.commit_id, date=str(c.created_at), title=c.title) for c in cs]
        print(f"commits of {name} (newest first):")
        for c in commits[name][:15]:
            print(f"  {c['date']}  {c['sha'][:8]}  {c['title'][:90]}")
    except Exception as e:
        print(f"could not list commits of {name}: {type(e).__name__}: {e}")

want = {s.rfilename: s.size for s in ds.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in PATTERNS)}
top = {}
for f, n in want.items():
    k = "/".join(f.split("/")[:2]) if f.startswith("outputs/") else f.split("/")[0]
    top[k] = (top.get(k, (0, 0))[0] + 1, top.get(k, (0, 0))[1] + (n or 0))
print(f"dataset files matching {PATTERNS}: {len(want)} files, {sum(v or 0 for v in want.values()) / 1e6:.1f} MB")
for k, (c, n) in sorted(top.items()):
    print(f"  {k}: {c} files, {n / 1e6:.1f} MB")
other = sorted({"/".join(s.rfilename.split("/")[:2]) for s in ds.siblings if s.rfilename not in want})
print("not downloaded (top-level entries):", other)

retry(lambda: snapshot_download(DATASET, repo_type="dataset", revision=ds.sha, local_dir=str(S),
                                allow_patterns=PATTERNS), "dataset download")
# The model goes to the HF cache under its branch name, so that offline loading by id works later.
model_path = retry(lambda: snapshot_download(MODEL), "model download")
print("model at", model_path, flush=True)

missing = [f for f, n in want.items() if not (S / f).is_file() or (n is not None and (S / f).stat().st_size != n)]
model_files = {s.rfilename: s.size for s in md.siblings}
model_missing = [f for f, n in model_files.items()
                 if not (Path(model_path) / f).exists() or (n is not None and (Path(model_path) / f).stat().st_size != n)]
manifest = dict(
    dataset=DATASET, dataset_sha=ds.sha, dataset_last_modified=str(ds.last_modified), patterns=PATTERNS,
    dataset_files=want, model=MODEL, model_sha_remote=md.sha, model_snapshot=Path(model_path).name,
    model_last_modified=str(md.last_modified), model_files=model_files, commits=commits,
    downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
)
out = S / "internals" / "download_manifest.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(manifest, indent=1))
print(f"wrote {out}")
print(f"dataset files missing or wrong size: {len(missing)} {missing[:10]}")
print(f"model files missing or wrong size: {len(model_missing)} {model_missing[:10]}")
assert not missing, "dataset download incomplete"
assert not model_missing, "model download incomplete"
assert Path(model_path).name == md.sha, (Path(model_path).name, md.sha)
print("DOWNLOAD OK")
