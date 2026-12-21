"""V1 Stage 6, step 4: the 8B in this harness against DJ's published 8B scores (section 10 of V1_BRIEF.md).

    export HF_HUB_CACHE=$HOME/vlm_context_data/hf/hub VLMCTX_MODEL=Qwen/Qwen3-VL-8B-Instruct
    export VLMCTX_OUT=$HOME/vlm_context_data/dj/outputs/qwen3-vl-8b-instruct
    sbatch --time=00:40:00 internals/slurm/gpu_py_v1.sh -I -B -u internals/scripts/v1_parity_8b.py

50 of the 208 matched present FSA items, drawn with seed 0, under `none` and `asserted`, clean pass, batch size 1.
DJ scored in batches, so small differences are expected. Pass: median |difference| at most 0.3 and the same
sign in at least 97% of the 100 rows. Stops with an error otherwise; a score missing from DJ's files is an error
too, not a skip. His clean score is the variant `orig` of the erase run (scripts/run.py).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import base as B  # noqa: E402
from vlm_context import config  # noqa: E402

N_ITEMS, MEDIAN_MAX, SIGN_MIN = 50, 0.3, 0.97


def dj_clean():
    """DJ's clean score per (item, caption) from the erase shards."""
    out = {}
    for f in sorted(Path(config.OUT_DIR).glob("erase*.jsonl")):
        for line in open(f):
            r = json.loads(line) if line.strip() else None
            if r and r["key"].endswith("|orig"):
                item, cond = r["key"].split("|")[:2]
                assert (item, cond) not in out or out[item, cond] == r["logodds"], r["key"]
                out[item, cond] = r["logodds"]
    return out


def main():
    print(f"free in home: {B.require_free_space():.1f} GB; DJ's scores: {config.OUT_DIR}")
    dj = dj_clean()
    items = random.Random(0).sample(sorted(B.matched_items(B.load_items()), key=lambda i: i["id"]), N_ITEMS)
    want = [(it["id"], c) for it in items for c in ("none", "asserted")]
    missing = [k for k in want if k not in dj]
    print(f"{len(dj)} clean scores by DJ; {len(want)} wanted, {len(missing)} missing")
    assert not missing, missing[:5]
    import torch
    import harness as H
    assert "8B" in config.MODEL_ID, config.MODEL_ID
    h = H.load()
    print(f"gpu={torch.cuda.get_device_name(0)} model={config.MODEL_ID} {h.n_layers} layers x {h.n_heads} heads", flush=True)
    rows = []
    for it in items:
        img = H.open_image(it["lccn"])
        for c in ("none", "asserted"):
            rows.append((it["id"], c, h.run(h.prepare(it, c, img)[0])["ld"], dj[it["id"], c]))
    mine, his = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    gap, same = np.abs(mine - his), (mine > 0) == (his > 0)
    print("\n| Caption | Rows | Median gap | 90th percentile | Largest | Same sign | Mean, here | Mean, DJ |\n|---|---|---|---|---|---|---|---|")
    for name, m in (("none", np.array([r[1] == "none" for r in rows])), ("asserted", np.array([r[1] == "asserted" for r in rows])), ("both", np.ones(len(rows), bool))):
        print(f"| {name} | {m.sum()} | {np.median(gap[m]):.4f} | {np.percentile(gap[m], 90):.4f} | {gap[m].max():.4f} | {100 * same[m].mean():.1f}% | {mine[m].mean():+.3f} | {his[m].mean():+.3f} |")
    for r, s in zip(rows, same):
        if not s:
            print(f"other sign: {r[0]} {r[1]}: here {r[2]:+.3f}, DJ {r[3]:+.3f}")
    assert np.median(gap) <= MEDIAN_MAX and same.mean() >= SIGN_MIN, f"STOP: 8B parity failed: median {np.median(gap):.4f} (limit {MEDIAN_MAX}), same sign {same.mean():.3f} (at least {SIGN_MIN})"
    print("8B PARITY OK")


if __name__ == "__main__":
    main()
