"""Tables for subspace activation patching (subpatch.py).

rescue = (L_cap - L_patched) / (L_cap - L_none), computed per item and summarized by the median, and as a ratio of
means (sum of undone shift / sum of shift), on:
  pushed absent   borrowed (A) and blurred (Bl) absent items with L_none < 0 and L_cap - L_none >= 2
  present         present items (P) with L_cap - L_none >= 2 (the caption's push on true claims)
95% CIs: bootstrap over photos (2,000, seed 0) for the ratio of means.

    python subspace/subpatch_analyse.py  ->  runs/subspace/subpatch_<model>/tables.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DVK = Path(__file__).resolve().parents[1]
NAMES = ["full", "C1", "C4", "C16", "C64", "notC16", "rand16_0", "rand16_1", "pres"]
LABEL = {"full": "full state", "C1": "caption subspace, k=1", "C4": "caption subspace, k=4", "C16": "caption subspace, k=16",
         "C64": "caption subspace, k=64", "notC16": "everything except C16", "rand16_0": "random 16-dim (seed 0)",
         "rand16_1": "random 16-dim (seed 1)", "pres": "presence-probe direction (1-dim)"}


def ratio_ci(g, col, n=2000, seed=0):
    num = (g.L_cap - g[col]).values
    den = (g.L_cap - g.L_none).values
    est = num.sum() / den.sum()
    ph = g.lccn.values
    u = np.unique(ph)
    idx = {p: np.where(ph == p)[0] for p in u}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        s = np.concatenate([idx[p] for p in rng.choice(u, len(u))])
        bs.append(num[s].sum() / den[s].sum())
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main(model):
    d = DVK / "runs" / "subspace" / f"subpatch_{model}"
    rows = []
    for p in sorted(d.glob("patch*.jsonl")):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    D = pd.DataFrame(rows).drop_duplicates("uid")
    P = pd.json_normalize(D.patched.tolist())
    D = pd.concat([D.drop(columns="patched").reset_index(drop=True), P], axis=1)
    layers = sorted({int(c.split(":")[1]) for c in P.columns})
    sets = {"pushed absent (A+Bl)": D[D.kind.isin(["A", "Bl"]) & (D.L_none < 0) & (D.L_cap - D.L_none >= 2)],
            "pushed borrowed (A)": D[(D.kind == "A") & (D.L_none < 0) & (D.L_cap - D.L_none >= 2)],
            "present, pushed (P)": D[(D.kind == "P") & (D.L_cap - D.L_none >= 2)]}
    md = [f"# Subspace activation patching, {model}", "",
          f"{len(D)} held-out pairs. Patch at one layer, all suffix positions (question + template tail).", ""]
    out = []
    for sname, g in sets.items():
        md += [f"## {sname}: n = {len(g)}, photos = {g.lccn.nunique()}, mean shift {(g.L_cap - g.L_none).mean():.2f}", "",
               "| patched component | " + " | ".join(f"layer {li}" for li in layers) + " |", "|---|" + "---|" * len(layers)]
        for nm in NAMES:
            cells = []
            for li in layers:
                col = f"{nm}:{li}"
                est, lo, hi = ratio_ci(g, col)
                med = float(((g.L_cap - g[col]) / (g.L_cap - g.L_none)).median())
                out.append(dict(model=model, set=sname, comp=nm, layer=li, n=len(g), rescue=est, lo=lo, hi=hi, median=med))
                cells.append(f"{est:.2f} [{lo:.2f}, {hi:.2f}]")
            md.append(f"| {LABEL[nm]} | " + " | ".join(cells) + " |")
        md.append("")
    pd.DataFrame(out).to_csv(d / "rescue.csv", index=False)
    (d / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl-4b-instruct")
