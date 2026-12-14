"""Sanity checks on an extract.py run (CPU):
1. logit lens at the last layer == L from the real head
2. L agrees with the cached vlm_context scores for the same (item, variant, caption)
3. image-position states are identical with and without a caption (needs --check-invariance run)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import config  # noqa: E402
from dvk.store import load_acts, load_scores  # noqa: E402

VC_OUT = config.SCRATCH / "outputs" / config.MODEL_SLUG


def cached():
    m = {}
    for name, var_map in (("erase.jsonl", {"orig": "orig", "erased": "blur"}), ("hardabsent.jsonl", {"orig": "orig"}),
                          ("grey.jsonl", {"grey": "grey"}), ("inpaint.jsonl", {"inpaint": "inpaint"})):
        p = VC_OUT / name
        if not p.exists():
            continue
        for l in open(p):
            r = json.loads(l)
            if r.get("wording", "exist") != "exist" or r["variant"] not in var_map:
                continue
            m[(r["item"], var_map[r["variant"]], r["cond"])] = r["logodds"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    a = ap.parse_args()
    S = load_scores(config.MODEL_SLUG, a.name)
    lens_last = np.array([r[-1] for r in S.lensL])
    d = np.abs(lens_last - S.L.values)
    print(f"1. |lensL[last] - L|: max {d.max():.4f} median {np.median(d):.4f} (n={len(S)})")
    c = cached()
    S["cached"] = [c.get((i, v, k)) for i, v, k in zip(S["item"], S.variant, S.cond)]
    m = S.dropna(subset=["cached"])
    if len(m):
        diff = (m.L - m.cached).abs()
        print(f"2. vs vlm_context cache: n={len(m)} median |diff| {diff.median():.3f}  p95 {diff.quantile(.95):.3f}  max {diff.max():.3f}"
              f"  sign agreement {(np.sign(m.L) == np.sign(m.cached)).mean():.3f}  r={np.corrcoef(m.L, m.cached)[0,1]:.4f}")
    else:
        print("2. no overlap with cache")
    A = load_acts(config.MODEL_SLUG, a.name, groups=("img",))["img"]
    key = S.set_index("uid")
    rel = []
    for uid, v in A.items():
        r = key.loc[uid]
        if r.cond == "none":
            continue
        u0 = f"{r['item']}|{r.variant}|none"
        if u0 in A:
            a0 = A[u0]
            rel.append(((v - a0).norm(dim=-1) / a0.norm(dim=-1)).max().item())
    if rel:
        print(f"3. image-token states, captioned vs none: max relative diff over layers {max(rel):.2e}, median {np.median(rel):.2e} (n={len(rel)} pairs)")
    else:
        print("3. no captioned image acts saved (run with --check-invariance)")


if __name__ == "__main__":
    main()
