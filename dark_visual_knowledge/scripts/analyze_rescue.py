"""B1/B2 rescue analysis and the B3 cross-tab (CPU).

B1: for each captioned target pair (caption names X) and arm a in {base, instr, see}:
      shift_a = L_a(caption) - L_a(none)      (same arm, same run file)
      rescue_a = 1 - shift_a / shift_base     (fraction of the caption push removed; base = 0)
    plus the false-yes rate with the caption, and the cost on present controls
    (erased/orig with asserted or answer, true captions; and caption-free present items).
B2: present items under non-naming captions: L(mark) - L(plain) for outline/dim vs their
    random-region controls; rescue of caption-induced misses (L_none > 0 > L_caption, plain image).
B3: per item: dark/lost call (headline probe) x which arm rescues (text: the push falls below 0
    or by >= 50%; patching: >= 50% undone at the val-chosen layer).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, config  # noqa: E402
from dvk.stats import boot_ci  # noqa: E402

TARGETS = [("natural_named", "orig", "full"), ("natural_named", "orig", "naming"), ("natural_pushed", "orig", "full"),
           ("erased", "blur", "asserted"), ("erased", "blur", "answer"), ("constructed", "orig", "asserted")]
TRUE_CTRL = [("erased", "orig", "asserted"), ("erased", "orig", "answer")]


def load(arm):
    p = OUT_ROOT / config.MODEL_SLUG / f"rescue_{arm}" / "scores.jsonl"
    if not p.exists():
        return None
    return pd.read_json(p, lines=True).drop_duplicates("uid").set_index("uid").L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    out = OUT_ROOT / config.MODEL_SLUG / a.name / "rescue"
    out.mkdir(parents=True, exist_ok=True)
    U = pd.read_json(DVK / "data" / "units.jsonl", lines=True).set_index("uid")
    arms = {k: load(k) for k in ("base", "instr", "see")}
    arms = {k: v for k, v in arms.items() if v is not None}
    rows = []
    if "base" in arms:
        P = []
        for src, var, cond in TARGETS + TRUE_CTRL:
            us = U[(U.source == src) & (U.variant == var) & (U.cond == cond)]
            for uid, r in us.iterrows():
                u0 = f"{r['item']}|{var}|none"
                rec = dict(uid=uid, item=r["item"], lccn=r.lccn, source=src, variant=var, cond=cond, split=r.split,
                           d1=r.get("d1"), c1=r.get("c1"))
                ok = True
                for k, L in arms.items():
                    if uid not in L.index or u0 not in L.index:
                        ok = False; break
                    rec[f"L0_{k}"], rec[f"L1_{k}"] = L[u0], L[uid]
                if ok:
                    P.append(rec)
        P = pd.DataFrame(P)
        for k in arms:
            P[f"shift_{k}"] = P[f"L1_{k}"] - P[f"L0_{k}"]
        P.to_csv(out / "text_pairs.csv", index=False)
        for (src, var, cond), g in P.groupby(["source", "variant", "cond"]):
            g = g[~((g.source == "erased") & (g.d1 == "yes") & (g.variant == "blur"))]
            for k in arms:
                if k == "base":
                    continue
                est, lo, hi = boot_ci(g, lambda d: 1 - d[f"shift_{k}"].sum() / d["shift_base"].sum(), n=a.nboot)
                push = g[(g.L0_base < 0) & (g.shift_base >= 2)]
                rows.append(dict(arm=k, pair=f"{src}/{var}/{cond}", n=len(g), shift_base=g.shift_base.mean(),
                                 shift_arm=g[f"shift_{k}"].mean(), rescue=est, lo=lo, hi=hi,
                                 yes_base=(g.L1_base > 0).mean(), yes_arm=(g[f"L1_{k}"] > 0).mean(),
                                 yes_none_base=(g.L0_base > 0).mean(), yes_none_arm=(g[f"L0_{k}"] > 0).mean(),
                                 n_push=len(push), flips_base=int((push.L1_base > 0).sum()),
                                 flips_arm=int((push[f"L1_{k}"] > 0).sum()),
                                 dL_none=(g[f"L0_{k}"] - g.L0_base).mean()))
        R = pd.DataFrame(rows)
        R.to_csv(out / "text_rescue.csv", index=False)
        print(R.round(3).to_string(index=False))

    # B2
    vp = OUT_ROOT / config.MODEL_SLUG / "rescue_visual"
    if (vp / "scores.jsonl").exists():
        L = pd.read_json(vp / "scores.jsonl", lines=True).drop_duplicates("uid").set_index("uid").L
        VU = pd.read_json(vp / "units.jsonl", lines=True)
        VU["L"] = VU.uid.map(L)
        VU = VU.dropna(subset=["L"])
        W = VU.pivot_table(index=["item", "lccn", "kind", "cond", "split"], columns="variant", values="L").reset_index()
        none = W[W.cond == "none"].set_index("item")["plain"]
        W["L_none_plain"] = W.item.map(none)
        vrows = []
        for (kind, cond), g in W.groupby(["kind", "cond"]):
            for v in ("outline", "dim", "outline_ctrl", "dim_ctrl"):
                if v not in g:
                    continue
                gg = g.dropna(subset=[v, "plain"])
                miss = gg[(gg.L_none_plain > 0) & (gg.plain < 0)] if cond != "none" else gg.iloc[0:0]
                est, lo, hi = boot_ci(gg, lambda d: (d[v] - d.plain).mean(), n=a.nboot)
                vrows.append(dict(kind=kind, cond=cond, mark=v, n=len(gg), dL=est, lo=lo, hi=hi,
                                  yes_plain=(gg.plain > 0).mean(), yes_mark=(gg[v] > 0).mean(),
                                  n_caption_misses=len(miss), misses_rescued=int((miss[v] > 0).sum()) if len(miss) else 0))
        V = pd.DataFrame(vrows)
        V.to_csv(out / "visual_rescue.csv", index=False)
        print(V.round(3).to_string(index=False))

    # B3 cross-tab: dark/lost call (headline probe, push set) x which intervention rescues the item
    rd = OUT_ROOT / config.MODEL_SLUG / a.name / "readout"
    lay = OUT_ROOT / config.MODEL_SLUG / a.name / "layers"
    if not (rd / "item_calls_x.csv.gz").exists():
        print("B3 skipped: no readout calls"); return
    hl = json.load(open(rd / "headline.json"))
    I = pd.read_csv(rd / "item_calls_x.csv.gz", usecols=lambda c: c in ("uid", "push", "source", "split", "lccn", f"call_{hl['layer']}"))
    I = I[I.push].rename(columns={f"call_{hl['layer']}": "call"})
    X = I.copy()
    flags = []
    if "base" in arms and (out / "text_pairs.csv").exists():
        P = pd.read_csv(out / "text_pairs.csv")
        X = X.merge(P[["uid"] + [c for c in P.columns if c.startswith(("L1_", "shift_"))]], on="uid", how="left")
        for k in arms:
            if k == "base":
                continue
            X[f"res_{k}"] = np.where(X[f"shift_{k}"].isna(), np.nan,
                                     ((X[f"L1_{k}"] < 0) | (X[f"shift_{k}"] <= 0.5 * X.shift_base)).astype(float))
            flags.append(f"res_{k}")
    if (lay / "patch_choice.json").exists() and (lay / "patch_long.csv.gz").exists():
        ch = json.load(open(lay / "patch_choice.json"))
        D = pd.read_csv(lay / "patch_long.csv.gz")
        for s in ("x", "suffix"):
            if ch.get(s) is None:
                continue
            d = D[(D.set == s) & (D.layer == ch[s])].drop_duplicates("uid").set_index("uid")
            frac = d.undone / d["shift"]
            X[f"res_patch_{s}{ch[s]}"] = X.uid.map((frac >= 0.5).astype(float))
            flags.append(f"res_patch_{s}{ch[s]}")
    crows = []
    for f in flags:
        Z = X.dropna(subset=[f])
        for grp, g in [("all", Z)] + list(Z.groupby("source")):
            for c in ("dark", "lost", "undecodable"):
                gc = g[g.call == c]
                if len(gc) == 0:
                    continue
                est, lo, hi = boot_ci(gc, lambda d: d[f].mean(), n=a.nboot)
                crows.append(dict(intervention=f, source=grp, call=c, n=len(gc), n_rescued=int(gc[f].sum()),
                                  rate=est, lo=lo, hi=hi))
    C = pd.DataFrame(crows)
    C.to_csv(out / "crosstab.csv", index=False)
    X.to_csv(out / "crosstab_items.csv", index=False)
    print(f"B3 (probe x layer {hl['layer']}, push set, val+test where rescue runs exist)")
    print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
