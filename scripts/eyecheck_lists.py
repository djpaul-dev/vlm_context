"""Tile lists + contact sheets for the eye checks (verdicts go in eyecheck/*.tsv, kept in git).

  c1  absent questions in the least-sure quarter (highest L with no caption, 'Is there X?') of
      either main model: is X actually in the photo?
  d1  matched present questions still answered yes after the blur (no caption) by either model:
      is another X visible outside the boxes?
Usage: python scripts/eyecheck_lists.py c1|d1
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config, data, extra  # noqa: E402

MODELS = ["qwen3-vl-4b-instruct", "gemma-4-12b-it"]
WORK = config.SCRATCH / "eyecheck"


def erase_rows(m):
    rows = [json.loads(l) for l in open(config.SCRATCH / "outputs" / m / "erase.jsonl")]
    return pd.DataFrame(rows)


def main(which):
    items = {it["id"]: it for it in data.load_items()}
    sel = {}
    for m in MODELS:
        d = erase_rows(m)
        if which == "c1":
            a = d[(d.kind == "absent") & (d.cond == "none") & (d.variant == "orig")]
            q1 = a[a.logodds >= a.logodds.quantile(0.75)]
            for _, r in q1.iterrows():
                sel.setdefault(r["item"], {})[m] = r["logodds"]
        else:
            ids = {it["id"] for it in extra.matched(items.values())}
            e = d[(d.cond == "none") & (d.variant == "erased") & d["item"].isin(ids) & (d.logodds > 0)]
            for _, r in e.iterrows():
                sel.setdefault(r["item"], {})[m] = r["logodds"]
    tiles = []
    for iid, ls in sorted(sel.items()):
        it = items[iid]
        sc = " ".join(f"{'Q' if k.startswith('qwen') else 'G'}{v:+.0f}" for k, v in ls.items())
        t = dict(id=iid, lccn=it["lccn"], label=f"{it['x']}   [{sc}]")
        if which == "d1":
            t["boxes"] = it["boxes"]
        tiles.append(t)
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / f"tiles_{which}.jsonl"
    p.write_text("".join(json.dumps(t) + "\n" for t in tiles))
    print(f"{which}: {len(tiles)} questions")
    subprocess.run([sys.executable, str(Path(__file__).parent / "contact_sheet.py"), str(p), str(WORK / f"sheets_{which}")], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
