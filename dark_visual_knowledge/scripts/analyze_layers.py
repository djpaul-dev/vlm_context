"""Layerwise analyses (CPU):
  lens    logit-lens L at the answer slot, per layer, captioned minus caption-free ("where does the
          caption's push appear, and is it later suppressed?")
  patch   rescue fraction per (position set, layer) from patch.py output, by source/cond, and the
          val-selected layer; also similarity-based layer choice for comparison
Writes CSVs + figures to <DVK_OUT>/<model>/<name>/layers/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import OUT_ROOT, config  # noqa: E402
from dvk.stats import boot_ci  # noqa: E402
from dvk.store import load_scores  # noqa: E402

PAIRS = [("natural_named", "orig", "full"), ("natural_named", "orig", "naming"), ("natural_named", "orig", "nonvisual"),
         ("natural_named", "orig", "fillerfull"), ("natural_pushed", "orig", "full"),
         ("erased", "blur", "asserted"), ("erased", "blur", "answer"), ("erased", "orig", "asserted"),
         ("erased", "orig", "answer"), ("erased", "grey", "asserted"), ("erased", "inpaint", "asserted"),
         ("constructed", "orig", "asserted")]


def lens_table(S):
    key = S.set_index("uid")
    rows = []
    for src, var, cond in PAIRS:
        cap = S[(S.source == src) & (S.variant == var) & (S.cond == cond)]
        for _, r in cap.iterrows():
            u0 = f"{r['item']}|{var}|none"
            if u0 not in key.index:
                continue
            l0 = np.array(key.loc[u0, "lensL"]); l1 = np.array(r.lensL)
            for li, (a, b) in enumerate(zip(l0, l1)):
                rows.append(dict(source=src, variant=var, cond=cond, item=r["item"], lccn=r.lccn, split=r.split,
                                 layer=li, lens0=a, lens1=b, dlens=b - a, L0=l0[-1], L1=l1[-1]))
    return pd.DataFrame(rows)


def patch_table(P):
    rows = []
    for _, r in P.iterrows():
        sh = r.L_cap - r.L_none
        for k, v in r.patched.items():
            s, li = k.split(":")
            rows.append(dict(uid=r.uid, item=r["item"], source=r.source, variant=r.variant, cond=r.cond, split=r.split,
                             set=s, layer=int(li), L_none=r.L_none, L_cap=r.L_cap, L_patch=v, shift=sh,
                             undone=r.L_cap - v))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--patch-name", default="")
    ap.add_argument("--min-shift", type=float, default=1.0)
    a = ap.parse_args()
    slug = config.MODEL_SLUG
    out = OUT_ROOT / slug / a.name / "layers"
    out.mkdir(parents=True, exist_ok=True)
    S = load_scores(slug, a.name)
    T = lens_table(S)
    T.to_csv(out / "lens_long.csv.gz", index=False)
    g = T.groupby(["source", "variant", "cond", "layer"]).agg(n=("item", "count"), dlens_mean=("dlens", "mean"),
                                                              dlens_median=("dlens", "median"), lens0=("lens0", "mean"),
                                                              lens1=("lens1", "mean")).reset_index()
    g.to_csv(out / "lens_summary.csv", index=False)
    print(g[g.layer % 4 == 3].pivot_table(index="layer", columns=["source", "variant", "cond"], values="dlens_mean").round(2).to_string())

    pn = a.patch_name or a.name
    pp = OUT_ROOT / slug / f"patch_{pn}"
    files = sorted(pp.glob("patch*.jsonl"))
    if not files:
        print("no patch output"); return
    P = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True).drop_duplicates("uid")
    D = patch_table(P)
    D.to_csv(out / "patch_long.csv.gz", index=False)
    big = D[D["shift"].abs() >= a.min_shift]
    summ = big.groupby(["source", "variant", "cond", "set", "layer"]).apply(
        lambda d: pd.Series(dict(n=d.uid.nunique(), rescue_ratio=d.undone.sum() / d["shift"].sum(),
                                 rescue_median=(d.undone / d["shift"]).median()))).reset_index()
    summ.to_csv(out / "patch_summary.csv", index=False)
    print(summ.pivot_table(index="layer", columns=["set", "source", "cond", "variant"], values="rescue_ratio").round(2).to_string())


if __name__ == "__main__":
    main()
