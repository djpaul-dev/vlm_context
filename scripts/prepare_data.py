"""Download claims.jsonl (pinned revision), the 350 photos from loc.gov, and the model weights;
then build data/items.jsonl. Runs on a CPU node (needs internet), not the login node.
"""
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config, data  # noqa: E402


def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image

    config.IMG_DIR.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(config.DATASET_REPO, "data/claims.jsonl", repo_type="dataset",
                        revision=config.DATASET_REVISION)
    config.CLAIMS.write_bytes(Path(p).read_bytes())
    recs = data.load_claims()
    print(f"claims: {len(recs)} photos")

    bad = []
    for i, r in enumerate(recs):
        dst = config.IMG_DIR / f"{r['lccn']}.jpg"
        if not dst.exists():
            req = urllib.request.Request(r["image_url"], headers={"User-Agent": "research-script/1.0"})
            for attempt in range(8):
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        tmp = dst.with_suffix(".part")
                        tmp.write_bytes(resp.read())
                        tmp.rename(dst)
                    break
                except Exception as e:  # network hiccup: back off and retry
                    print(f"  retry {r['lccn']}: {e}")
                    time.sleep(5 * (attempt + 1))
            time.sleep(0.3)  # be polite to loc.gov
        if not dst.exists():
            bad.append((r["lccn"], "missing")); continue
        with Image.open(dst) as im:
            if im.size != (r["image_width"], r["image_height"]):
                bad.append((r["lccn"], f"size {im.size} != {(r['image_width'], r['image_height'])}"))
        if (i + 1) % 50 == 0:
            print(f"  images {i + 1}/{len(recs)}")
    print(f"image problems: {len(bad)}", bad[:20])

    items = data.build_items(recs)
    with open(config.ITEMS, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    kinds = Counter(it["kind"] for it in items)
    avail = Counter((it["kind"], c) for it in items for c, v in it["captions"].items() if v is not None)
    print(f"items: {dict(kinds)}")
    for k in ("present", "absent"):
        print(f"  {k} caption availability:", {c: avail[(k, c)] for c in config.CONDITIONS})
    print("  answer sentence mentions head noun:",
          sum(it.get("answer_mentions_head", False) for it in items if it["kind"] == "present"))
    for it in items[:4]:
        print(json.dumps(it, indent=1)[:1500])

    # Compute-node DNS is flaky: retry; snapshot_download resumes partial files.
    for attempt in range(10):
        try:
            path = snapshot_download(config.MODEL_ID)
            print("model at", path)
            break
        except Exception as e:
            print(f"  model download retry {attempt + 1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(20 * (attempt + 1))
    else:
        raise SystemExit("model download failed after 10 attempts")
    if bad:
        raise SystemExit(f"{len(bad)} images missing or wrong size; rerun this job")


if __name__ == "__main__":
    main()
