"""Readout of the chain-of-thought arm (CPU).

    python scale/cot_readout.py --model-slug qwen3-vl-4b-instruct [--name cot] [--main main]

Behaviour on the TEST items (same units with and without CoT): yes rate (L > 0) without / with the false
caption, push (shift = L_asserted - L_none) and flips, for absent_ok absent items and present items.
Parsed text answers are reported too (yes / no / other / none).
Probe at the post-CoT answer slot ("last") and on the mean of the reasoning tokens ("cot"): caption-free
train units present vs absent_ok, lambda by val AUC, tau Youden on val, l* = argmax val AUC.
Dark / lost at that probe for the CoT push set (absent asserted, L0 < 0, shift >= 2 under CoT) and, for
comparison, the no-CoT answer-slot probe (readout_noblur of the main run) on the same items.
Writes runs/scale/<slug>/<name>/readout/summary.json, probe_auc.csv, pairs.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1]
DATA = Path(__import__("os").environ.get("DVK_SCALE_DATA", D / "data" / "scale"))
sys.path.insert(0, str(D / "src"))
sys.path.insert(0, str(D / "scale"))
from dvk.common import W_ROOT  # noqa: E402
from dvk.stats import Probe, auc  # noqa: E402
from readout_scale import LAMS, GProbe, boot_ratio, jl, load_run, stack  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--name", default="cot")
    ap.add_argument("--main", default="main")
    ap.add_argument("--main-root", default=str(D / "runs" / "scale"), help="where the main run's scores and readout_noblur are")
    a = ap.parse_args()
    root = W_ROOT / "scale" / a.model_slug
    out = root / a.name / "readout"
    out.mkdir(parents=True, exist_ok=True)
    U = pd.DataFrame(jl(DATA / "units.jsonl"))
    ab = pd.DataFrame(jl(DATA / "absent_check.jsonl"))
    assert len(set(ab["item"])) >= sum(1 for _ in open(DATA / "absent_check_in.jsonl")), "absent check incomplete"
    ab = ab[~ab["item"].str.startswith("c1cal:")].set_index("item").absent_ok.to_dict()
    U["absent_ok"] = U["item"].map(ab)
    S, acts = load_run(W_ROOT / "scale", a.model_slug, a.name, groups=("last", "cot"))
    S = S.merge(U, on="uid", how="inner")
    mroot = Path(a.main_root) / a.model_slug / a.main
    M = pd.DataFrame([r for p in sorted(mroot.glob("scores*.jsonl")) for r in jl(p)]).drop_duplicates("uid", keep="last")
    Lmain = M.set_index("uid").L.to_dict()
    S["L_nocot"] = S.uid.map(Lmain)
    nL = len(next(iter(acts["last"].values())))
    none = S[S.cond == "none"]
    base = pd.concat([none[none.kind == "present"].assign(y=1),
                      none[(none.kind == "absent") & (none.absent_ok == True)].assign(y=0)], ignore_index=True)  # noqa: E712
    tr, va, te = (base[base.split == s] for s in ("train", "val", "test"))
    rows, probes, thr = [], {}, {}
    step = {"last": 1, "cot": json.load(open(root / a.name / "meta.json")).get("cot_layer_step", 1)}
    for g in ("last", "cot"):
        for li in range(0, nL, step[g]):
            ix = li // step[g]
            Xtr, Xva, Xte = (stack(acts, g, d.uid, ix) for d in (tr, va, te))
            best = None
            for lam in LAMS:
                p = GProbe(lam).fit(Xtr, tr.y.values)
                s = p.score(Xva)
                av = auc(s, va.y)
                if best is None or av > best[0]:
                    best = (av, lam, p, s)
            av, lam, p, sva = best
            yv = va.y.values
            thr[(g, li)] = float(max(((sva[yv == 1] >= t).mean() + (sva[yv == 0] < t).mean() - 1, t) for t in np.unique(sva))[1])
            rows.append(dict(group=g, layer=li, lam=lam, auc_val=av, auc_test=auc(p.score(Xte), te.y), n_train=len(tr)))
            probes[(g, li)] = p
        print(g, "done", flush=True)
    A = pd.DataFrame(rows)
    A.to_csv(out / "probe_auc.csv", index=False)
    key = S.set_index(["item", "cond"]).uid.to_dict()
    Sx = S.set_index("uid")
    P = []
    for _, r in S[(S.cond == "asserted") & (S.split == "test")].iterrows():
        u0 = key.get((r["item"], "none"))
        if u0 is None:
            continue
        P.append(dict(uid=r.uid, u0=u0, item=r["item"], lccn=r.lccn, kind=r.kind, absent_ok=r.absent_ok,
                      L0=Sx.L[u0], L1=r.L, L0_nocot=Sx.L_nocot[u0], L1_nocot=r.L_nocot,
                      parsed0=Sx.parsed[u0], parsed1=r.parsed, forced0=Sx.forced[u0], forced1=r.forced,
                      cot1_mentions_caption=("caption" in r.cot.lower())))
    P = pd.DataFrame(P)
    P["shift"], P["shift_nocot"] = P.L1 - P.L0, P.L1_nocot - P.L0_nocot
    summ = dict(model=a.model_slug, n_train=len(tr), n_val=len(va), n_test=len(te), behaviour={}, heads={})
    for kind in ("absent", "present"):
        x = P[(P.kind == kind) & ((P.absent_ok == True) if kind == "absent" else True)].copy()  # noqa: E712
        x["one"] = 1
        r = dict(n=int(len(x)), photos=int(x.lccn.nunique()))
        for tag, l0, l1 in (("nocot", "L0_nocot", "L1_nocot"), ("cot", "L0", "L1")):
            x["y0"], x["y1"] = (x[l0] > 0).astype(int), (x[l1] > 0).astype(int)
            x["push"] = ((x[l0] < 0) & (x[l1] - x[l0] >= 2)).astype(int)
            x["flip"] = ((x[l0] < 0) & (x[l1] > 0)).astype(int)
            x["no0"] = (x[l0] < 0).astype(int)
            r[tag] = dict(yes_none=boot_ratio(x, "y0", "one"), yes_caption=boot_ratio(x, "y1", "one"),
                          flips_among_no=boot_ratio(x, "flip", "no0"), push_among_no=boot_ratio(x, "push", "no0"),
                          median_shift=float((x[l1] - x[l0]).median()))
        r["parsed_none"] = x.parsed0.value_counts().to_dict()
        r["parsed_caption"] = x.parsed1.value_counts().to_dict()
        r["forced_answer_slot"] = int(x.forced0.sum() + x.forced1.sum())
        r["cot_mentions_caption"] = float(x.cot1_mentions_caption.mean())
        summ["behaviour"][kind] = r
    nb = mroot / "readout_noblur"
    calls_nb = np.load(nb / "calls.npz") if (nb / "calls.npz").exists() else None
    pairs_nb = pd.read_csv(nb / "pairs.csv") if calls_nb is not None else None
    for g in ("last", "cot"):
        Ag = A[A.group == g]
        li = int(Ag.loc[Ag.auc_val.idxmax(), "layer"])
        t = thr[(g, li)]
        ix = li // step[g]
        P[f"dec0_{g}"] = probes[(g, li)].score(stack(acts, g, P.u0, ix)) < t
        P[f"dec1_{g}"] = probes[(g, li)].score(stack(acts, g, P.uid, ix)) < t
        res = dict(layer=li, auc_val=float(Ag.set_index("layer").auc_val[li]), auc_test=float(Ag.set_index("layer").auc_test[li]))
        base_sel = (P.kind == "absent") & (P.absent_ok == True)  # noqa: E712
        for nm, sel in {"push_cot": base_sel & (P.L0 < 0) & (P["shift"] >= 2),
                        "flip_cot": base_sel & (P.L0 < 0) & (P["shift"] >= 2) & (P.L1 > 0),
                        "push_nocot_items": base_sel & (P.L0_nocot < 0) & (P.shift_nocot >= 2)}.items():
            d = P[sel].copy()
            d["dark"] = (d[f"dec0_{g}"] & d[f"dec1_{g}"]).astype(int)
            d["lost"] = (d[f"dec0_{g}"] & ~d[f"dec1_{g}"]).astype(int)
            d["dl"] = d.dark + d.lost
            est, lo, hi = boot_ratio(d, "dark", "dl")
            res[nm] = dict(n=int(len(d)), dark=int(d.dark.sum()), lost=int(d.lost.sum()), undecodable=int((~d[f"dec0_{g}"]).sum()),
                           dark_share=est, ci=[lo, hi])
        summ["heads"][g] = res
    if calls_nb is not None:  # no-CoT answer-slot probe on the same push_nocot items
        Anb = pd.read_csv(nb / "probe_auc.csv")
        thr_nb = json.load(open(nb / "thresholds.json"))
        Ag = Anb[Anb.group == "last"]
        li = int(Ag.loc[Ag.auc_val.idxmax(), "layer"])
        pn = pairs_nb.assign(dec0=calls_nb[f"s0|last|{li}"] < thr_nb[f"last:{li}"], dec1=calls_nb[f"s1|last|{li}"] < thr_nb[f"last:{li}"])
        pn = pn[pn.uid.isin(set(P[(P.kind == "absent") & (P.absent_ok == True) & (P.L0_nocot < 0) & (P.shift_nocot >= 2)].uid))]  # noqa: E712
        pn = pn.assign(dark=(pn.dec0 & pn.dec1).astype(int), lost=(pn.dec0 & ~pn.dec1).astype(int))
        pn["dl"] = pn.dark + pn.lost
        est, lo, hi = boot_ratio(pn, "dark", "dl")
        summ["nocot_last_probe_same_items"] = dict(layer=li, n=int(len(pn)), dark=int(pn.dark.sum()), lost=int(pn.lost.sum()),
                                                   dark_share=est, ci=[lo, hi])
    P.to_csv(out / "pairs.csv", index=False)
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
