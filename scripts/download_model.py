"""Download a model snapshot into $HF_HOME with retries (compute-node network is flaky).
Usage: python scripts/download_model.py google/gemma-4-31B-it ["*.json,*.safetensors"]
The optional second argument limits which files are fetched (comma-separated glob patterns)."""
import sys
import time

from huggingface_hub import snapshot_download

model_id = sys.argv[1]
allow = sys.argv[2].split(",") if len(sys.argv) > 2 else None
for attempt in range(30):
    try:
        print("model at", snapshot_download(model_id, allow_patterns=allow), flush=True)
        break
    except Exception as e:  # resumes partial files on the next attempt
        print(f"retry {attempt + 1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        time.sleep(min(300, 20 * (attempt + 1)))
else:
    raise SystemExit("download failed")
