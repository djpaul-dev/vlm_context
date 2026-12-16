"""Convert the POPE parquet shards to runs/pope/<category>.jsonl + JPEG files (one-off; needs pyarrow from runs/pylib)."""
import io, json, sys
from pathlib import Path
DVKP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DVKP / "runs" / "pylib"))
import pyarrow.parquet as pq
src = sorted((DVKP / "runs" / "hf_hub" / "datasets--lmms-lab--POPE" / "snapshots").glob("*/data/*.parquet"))
out = DVKP / "runs" / "pope"; (out / "img").mkdir(parents=True, exist_ok=True)
rows = []
for f in src:
    t = pq.read_table(f).to_pylist()
    for r in t:
        name = f"{r['image_source']}.jpg"
        p = out / "img" / name
        if not p.exists():
            p.write_bytes(r["image"]["bytes"])
        rows.append(dict(question_id=str(r["question_id"]), question=r["question"], answer=r["answer"],
                         image_source=r["image_source"], category=r["category"], img=name))
with open(out / "pope.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print(len(rows), "rows", {c: sum(r["category"] == c for r in rows) for c in set(r["category"] for r in rows)})
