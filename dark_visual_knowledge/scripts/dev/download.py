"""Step 4 downloads into dark_visual_knowledge/runs/hf_hub (the free fileset is over quota).
Pinned revisions are printed and saved to runs/hf_hub/revisions.json."""
import json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download, HfApi
cache = Path(os.environ["HF_HUB_CACHE"])
revs = {}
for rid, kind, allow in [("lmms-lab/POPE", "dataset", ["data/*.parquet", "README.md"]),
                         ("OpenGVLab/InternVL3-8B-hf", "model", None)]:
    rev = HfApi().repo_info(rid, repo_type=kind).sha
    p = snapshot_download(rid, repo_type=kind, revision=rev, allow_patterns=allow, cache_dir=cache)
    revs[rid] = rev
    print(rid, rev, p, flush=True)
json.dump(revs, open(cache / "revisions.json", "w"), indent=1)
