"""Analyse latecheck.py: what each ablation does to L, by unit kind.

Per config: mean dL = L_ablated - L_base for
  false (captioned, object absent), true (captioned, object present), none_* (caption-free).
check = dL(false) - dL(none, same image: none_absent for constructed, none_blur for erased blur)
  > 0 means the component pulls L DOWN specifically when a false caption is present (a "check").
yes_made = share of false units with L_base <= 0 that the ablation pushes to L > 0.
Bootstrap over photos (1000, seed 0) for check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import W_ROOT, config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="layers")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    d = W_ROOT / config.MODEL_SLUG / "latecheck" / a.name
    rows = [json.loads(l) for p in sorted(d.glob("late*.jsonl")) for l in open(p) if l.strip()]
    recs = []
    for r in rows:
        base = r["L"]["base"]
        for k, v in r["L"].items():
            if k != "base":
                recs.append(dict(uid=r["uid"], item=r["item"], lccn=r["item"].split("_")[0], variant=r["variant"],
                                 source=r["source"], kind=r["kind"], cfg=k, Lb=base, La=v, dL=v - base))
    D = pd.DataFrame(recs)
    print(f"[{config.MODEL_SLUG}] {a.name}: units={D.uid.nunique()}", D.drop_duplicates("uid").kind.value_counts().to_dict())
    # pair false with its caption-free twin for the check contrast
    twin = D[D.kind.str.startswith("none")].set_index(["item", "variant", "cfg"]).dL
    F = D[D.kind == "false"].copy()
    F["dL_twin"] = [twin.get((i, v, c), np.nan) for i, v, c in zip(F.item, F.variant, F.cfg)]
    T = D[D.kind == "true"].copy()
    T["dL_twin"] = [twin.get((i, v, c), np.nan) for i, v, c in zip(T.item, T.variant, T.cfg)]
    out = []
    rng = np.random.default_rng(0)
    for cfg, G in F.groupby("cfg"):
        G = G.dropna(subset=["dL_twin"])
        c = (G.dL - G.dL_twin).values
        ph = G.lccn.unique()
        idx = {p: np.where(G.lccn.values == p)[0] for p in ph}
        bs = [c[np.concatenate([idx[p] for p in rng.choice(ph, len(ph))])].mean() for _ in range(1000)] if len(ph) > 1 else [np.nan]
        tg = T[T.cfg == cfg].dropna(subset=["dL_twin"])
        no = G[G.Lb <= 0]
        lay = cfg.split(":")[1]
        out.append(dict(cfg=cfg, block=cfg.split(":")[0], layer=int(lay.split("-")[0]), last=int(lay.split("-")[-1]),
                        head=int(cfg.split(":")[2]) if cfg.startswith("head") else -1,
                        n=len(G), dL_false=G.dL.mean(), dL_twin=G.dL_twin.mean(), check=c.mean(),
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                        dL_true=tg.dL.mean(), check_true=(tg.dL - tg.dL_twin).mean(),
                        yes_made=(no.La > 0).mean() if len(no) else np.nan, n_no=len(no)))
    S = pd.DataFrame(out).sort_values(["block", "layer", "head"])
    S.to_csv(d / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print(S.round(3).to_string(index=False))
    print("\nTOP by check:")
    print(S.sort_values("check", ascending=False).head(a.top).round(3).to_string(index=False))
    base = D.drop_duplicates("uid")
    print("\nbase L by kind:", base.groupby("kind").Lb.agg(["mean", "count"]).round(2).to_dict())
    print("base yes-rate by kind:", base.groupby("kind").Lb.apply(lambda x: (x > 0).mean()).round(3).to_dict())


if __name__ == "__main__":
    main()
