"""Upload data/ and outputs/ (raw scores + reports) to a Hugging Face dataset repo.

Stages a hard-linked copy of the files in scratch (no extra disk space), then uploads them in
commits of --batch files, skipping files already in the repo. A batch that stalls longer than
--timeout seconds ends the process with exit code 3; rerun (slurm/05_upload_hf.sh loops) to resume.
Token: read by huggingface_hub from $HF_HOME/token (never stored in this repo).
Usage: python scripts/upload_hf.py [--repo DJPAUL25/vlm_context] [--private]
"""
import argparse
import os
import shutil
import threading
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config  # noqa: E402
from huggingface_hub import CommitOperationAdd, HfApi  # noqa: E402


def link_tree(src, dst, keep):
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if p.is_file() and keep(rel):
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            if q.exists() and not os.path.samefile(p, q):  # source was replaced (or copied): refresh
                q.unlink()
            if not q.exists():
                try:
                    os.link(p, q)
                except OSError:  # another filesystem (the repo's eyecheck/): copy instead
                    shutil.copy2(p, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="DJPAUL25/vlm_context")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    stage = config.SCRATCH / "hf_upload"
    link_tree(config.SCRATCH / "data", stage / "data",
              lambda r: r.suffix == ".jsonl" or (r.parts[0] == "images" and r.suffix == ".jpg"))
    link_tree(config.SCRATCH / "outputs", stage / "outputs",
              lambda r: len(r.parts) >= 2 and (r.suffix == ".jsonl" or r.parts[1].startswith("report")))
    link_tree(config.SCRATCH / "inpaint", stage / "inpaint", lambda r: r.suffix in (".png", ".jsonl"))
    repo_dir = Path(__file__).resolve().parents[1]
    link_tree(repo_dir / "eyecheck", stage / "eyecheck", lambda r: r.suffix == ".tsv")
    shutil.copy(Path(__file__).resolve().parents[1] / "hf_card" / "README.md", stage / "README.md")
    n = sum(1 for p in stage.rglob("*") if p.is_file() and ".cache" not in p.parts)
    print(f"staged {n} files in {stage}", flush=True)

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    have = {f.path: f.size for f in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True)
            if hasattr(f, "size")}
    todo = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file() and ".cache" not in p.parts)
    # new files, files whose size changed (appended scores, regenerated reports), and the card
    todo = [t for t in todo if have.get(t) != (stage / t).stat().st_size or t == "README.md"]
    print(f"{len(have)} files already on the hub, {len(todo)} to upload", flush=True)
    for b in range(0, len(todo), args.batch):
        chunk = todo[b : b + args.batch]
        ops = [CommitOperationAdd(path_in_repo=t, path_or_fileobj=str(stage / t)) for t in chunk]
        done = threading.Event()
        watchdog = threading.Timer(args.timeout, lambda: done.is_set() or os._exit(3))
        watchdog.start()
        api.create_commit(args.repo, repo_type="dataset", operations=ops,
                          commit_message=f"Add files {b + 1}-{b + len(chunk)} of {len(todo)}")
        done.set(); watchdog.cancel()
        print(f"  committed {b + len(chunk)}/{len(todo)}", flush=True)
    files = api.list_repo_files(args.repo, repo_type="dataset")
    print(f"done: {len(files)} files at https://huggingface.co/datasets/{args.repo}", flush=True)


if __name__ == "__main__":
    main()
