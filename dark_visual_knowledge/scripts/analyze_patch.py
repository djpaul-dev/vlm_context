"""Patching analysis (CPU), following the pre-registered rules in RESULTS.md section 0.

1. Layer choice on val, report on test:
     x       layer with the highest pooled val rescue (target pairs)
     suffix  earliest layer whose pooled val rescue >= 0.5
     last    shown as a curve only (trivially ~1 at late layers)
2. Similarity-based layer choice for comparison (rule fixed before looking at the data,
   2026-12-13 ~06:30): per layer, the mean cosine distance (1 - cos) between the captioned and
   caption-free mean-pooled states at the X tokens, over val target pairs. Chosen layer = the
   earliest layer whose distance reaches 50% of its maximum over layers, snapped to the nearest
   patched layer. Test rescue at that layer is compared with the val-rescue choice.
3. Dark vs lost: join with readout calls (item_calls_x.csv.gz, headline layer) and compare rescue
   ratio for dark vs lost pairs in the push set at the chosen layers (photo-clustered CIs, and a
   CI on the difference).

rescue ratio = sum(L_cap - L_patched) / sum(L_cap - L_none) over pairs with |shift| >= 1.
Writes <DVK_OUT>/<model>/<name>/layers/patch_choice.json, patch_test.csv, patch_similarity.csv,
patch_darklost.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import OUT_ROOT, config  # noqa: E402
from dvk.stats import boot_ci  # noqa: E402
from dvk.store import load_acts, load_units  # noqa: E402

TARGET = {("natural_named", "orig", "full"), ("natural_named", "orig", "naming"), ("natural_pushed", "orig", "full"),
          ("erased", "blur", "asserted"), ("constructed", "orig", "asserted")}


def ratio(d):
    s = d["shift"].sum()
    return float(d.undone.sum() / s) if s != 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--min-shift", type=float, default=1.0)
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    slug = config.MODEL_SLUG
    base = OUT_ROOT / slug / a.name
    out = base / "layers"
    D = pd.read_csv(out / "patch_long.csv.gz")
    U = load_units()[["uid", "lccn", "d1", "c1"]]
    D = D.merge(U, on="uid", how="left")
    D["key"] = list(zip(D.source, D.variant, D.cond))
    D["target"] = D.key.isin(TARGET)
    D = D[D["shift"].abs() >= a.min_shift]
    layers = sorted(D.layer.unique())

    # 1. val choice
    V = D[D.target & (D.split == "val")]
    cv = V.groupby(["set", "layer"]).apply(ratio).rename("val_rescue").reset_index()
    cv.to_csv(out / "patch_val_curve.csv", index=False)
    cx = cv[cv.set == "x"].set_index("layer").val_rescue
    lx = int(cx.idxmax())
    cs = cv[cv.set == "suffix"].set_index("layer").val_rescue
    ok = cs[cs >= 0.5]
    ls = int(ok.index.min()) if len(ok) else None
    choice = dict(x=lx, x_val_rescue=float(cx[lx]), suffix=ls, suffix_val_rescue=float(cs[ls]) if ls is not None else None)

    # 2. similarity choice
    P = D[D.target & (D.split == "val")].drop_duplicates("uid")
    P = P.assign(u0=P.uid.str.rsplit("|", n=1).str[0] + "|none")
    acts = load_acts(slug, a.name, groups=("x",), uids=set(P.uid) | set(P.u0))["x"]
    rows = []
    for _, r in P.iterrows():
        if r.uid not in acts or r.u0 not in acts:
            continue
        A, B = acts[r.uid], acts[r.u0]  # (n_layers, H)
        cos = torch.nn.functional.cosine_similarity(A, B, dim=-1).numpy()
        for li, c in enumerate(cos):
            rows.append(dict(uid=r.uid, source=r.source, layer=li, cosdist=1 - float(c)))
    Sm = pd.DataFrame(rows)
    sim = Sm.groupby("layer").cosdist.agg(["mean", "count"]).reset_index()
    sim.to_csv(out / "patch_similarity.csv", index=False)
    mx = sim["mean"].max()
    l_sim_raw = int(sim[sim["mean"] >= 0.5 * mx].layer.min())
    l_sim = int(min(layers, key=lambda l: (abs(l - l_sim_raw), l)))
    choice.update(similarity_raw=l_sim_raw, similarity=l_sim, similarity_max_layer=int(sim.loc[sim["mean"].idxmax(), "layer"]))

    # test reporting
    T = D[D.split == "test"]
    trows = []
    picks = [("x", lx, "val-rescue"), ("x", l_sim, "similarity"), ("suffix", l_sim, "similarity")]
    if ls is not None:
        picks.append(("suffix", ls, "val-rescue"))
    for s, li, how in picks:
        for lab, d in T[(T.set == s) & (T.layer == li)].groupby(T.source + "/" + T.variant + "/" + T.cond):
            est, lo, hi = boot_ci(d, ratio, n=a.nboot)
            trows.append(dict(set=s, layer=li, chosen_by=how, pair=lab, n=d.uid.nunique(), rescue=est, lo=lo, hi=hi,
                              mean_shift=d["shift"].mean()))
        d = T[(T.set == s) & (T.layer == li) & T.target]
        est, lo, hi = boot_ci(d, ratio, n=a.nboot)
        trows.append(dict(set=s, layer=li, chosen_by=how, pair="ALL_TARGETS", n=d.uid.nunique(), rescue=est, lo=lo, hi=hi,
                          mean_shift=d["shift"].mean()))
    TT = pd.DataFrame(trows)
    TT.to_csv(out / "patch_test.csv", index=False)
    print(json.dumps(choice))
    print(TT.round(3).to_string(index=False))

    # 3. dark vs lost
    rd = base / "readout"
    if (rd / "item_calls_x.csv.gz").exists():
        hl = json.load(open(rd / "headline.json"))
        I = pd.read_csv(rd / "item_calls_x.csv.gz", usecols=lambda c: c in ("uid", "push", f"call_{hl['layer']}"))
        I = I.rename(columns={f"call_{hl['layer']}": "call"})
        J = D.merge(I, on="uid", how="inner")
        J = J[J.push & J.call.isin(["dark", "lost"])]
        drows = []
        for s, li, how in picks:
            for sp in ("test", "val+test"):
                d = J[(J.set == s) & (J.layer == li) & ((J.split == "test") if sp == "test" else True)]
                for grp, dd in [("all", d)] + list(d.groupby("source")):
                    r = dict(set=s, layer=li, chosen_by=how, split=sp, source=grp, probe_layer=hl["layer"])
                    for c in ("dark", "lost"):
                        x = dd[dd.call == c]
                        est, lo, hi = boot_ci(x, ratio, n=a.nboot) if len(x) else (float("nan"),) * 3
                        r.update({f"n_{c}": x.uid.nunique(), f"rescue_{c}": est, f"lo_{c}": lo, f"hi_{c}": hi})
                    if r["n_dark"] and r["n_lost"]:
                        est, lo, hi = boot_ci(dd, lambda z: ratio(z[z.call == "dark"]) - ratio(z[z.call == "lost"]), n=a.nboot)
                        r.update(diff=est, diff_lo=lo, diff_hi=hi)
                    drows.append(r)
        DL = pd.DataFrame(drows)
        DL.to_csv(out / "patch_darklost.csv", index=False)
        print(DL.round(3).to_string(index=False))
    else:
        print("no readout calls yet; skipped dark/lost patching comparison")
    json.dump(choice, open(out / "patch_choice.json", "w"), indent=1)


if __name__ == "__main__":
    main()
