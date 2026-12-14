"""A3 readout: train presence probes on caption-free original-vs-erased pairs, validate them,
then ask whether "X absent" is still decodable in captioned runs (dark) or not (lost).

Probe training data: source=erased, cond=none, variant orig (label 1) vs blur (label 0), train
photos only, excluding items where another X is visible outside the boxes (d1 == yes).
Lambda per (group, layer) chosen on val AUC. Threshold tau: Youden-optimal on caption-free val
pairs (pre-registered rule, see RESULTS.md). Decodable-absent <=> probe score < tau.

Outputs in <DVK_OUT>/<model>/<name>/readout/: probe_auc.csv, validation.csv, darklost_*.csv,
item_calls.parquet-like csv, probes.pt (weights for the chosen layers).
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
from dvk.stats import Probe, auc, boot_ci  # noqa: E402
from dvk.store import load_acts, load_scores, meta  # noqa: E402

GROUPS = ["img", "box", "x", "last", "suffix"]
LAMS = [1e-3, 1e-2, 1e-1, 1.0]
# captioned pairs whose caption names X: (source, variant, cond)
TARGETS = [("natural_named", "orig", "full"), ("natural_named", "orig", "naming"),
           ("natural_pushed", "orig", "full"),
           ("erased", "blur", "asserted"), ("erased", "blur", "answer"),
           ("erased", "grey", "asserted"), ("erased", "inpaint", "asserted"),
           ("constructed", "orig", "asserted")]
# captions that do not name X, and true captions on present X: controls for probe drift
CONTROLS = [("natural_named", "orig", "nonvisual"), ("natural_named", "orig", "fillerfull"),
            ("erased", "orig", "asserted"), ("erased", "orig", "answer")]


def stack(acts, g, uids, li):
    return np.stack([acts[g][u][li].float().numpy() for u in uids])


def margin_bin(L):
    return pd.cut(L, [-np.inf, -10, -5, 0, np.inf], labels=["L0<-10", "-10..-5", "-5..0", "L0>0"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--report-split", default="test", help="split for headline dark/lost tables")
    ap.add_argument("--train", default="mixed", choices=["mixed", "blur_only"])
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()
    slug = config.MODEL_SLUG
    out = OUT_ROOT / slug / args.name / ("readout" + args.out_tag)
    out.mkdir(parents=True, exist_ok=True)
    S = load_scores(slug, args.name)
    nL = meta(slug, args.name)["n_layers"]
    acts = load_acts(slug, args.name, dtype=torch.bfloat16)
    groups = [g for g in args.groups.split(",") if acts[g]]
    layers = list(range(0, nL, args.layer_step))

    have = set(acts["last"])
    S = S[S.uid.isin(have)].copy()
    key = S.set_index(["item", "variant", "cond"]).uid.to_dict()
    none = S[S.cond == "none"]
    erased_ok = (none.source == "erased") & (none.d1 != "yes")
    if args.train == "blur_only":  # the confounded contrast: original vs object-blurred only
        er0 = none[erased_ok & none.variant.isin(["orig", "blur"])]
        er0 = er0[er0.groupby("item").uid.transform("count") == 2]
        er0 = er0.assign(y=(er0.variant == "orig").astype(int))
    else:  # mixed: blur artifacts in both classes (random-box blur keeps the label)
        pos_ = none[erased_ok & none.variant.isin(["orig", "control"])]
        neg_e = none[erased_ok & (none.variant == "blur")]
        neg_c = none[(none.source == "constructed") & none.variant.isin(["orig", "control"]) & ~none.c1.isin(["present", "ambiguous"])]
        er0 = pd.concat([pos_.assign(y=1), neg_e.assign(y=0), neg_c.assign(y=0)], ignore_index=True)
    tr, va, te = (er0[er0.split == s] for s in ("train", "val", "test"))
    print(f"probe training rows ({args.train}): train {len(tr)} (pos {tr.y.sum()}) val {len(va)} test {len(te)}", flush=True)

    rows, probes = [], {}
    rng = np.random.default_rng(0)
    for g in groups:
        ok = lambda d: d[d.uid.isin(set(acts[g]))]
        trg, vag, teg = ok(tr), ok(va), ok(te)
        if len(trg) < 20:
            continue
        for li in layers:
            Xtr, Xva, Xte = (stack(acts, g, d.uid, li) for d in (trg, vag, teg))
            if np.isnan(Xtr).any():
                keep = ~np.isnan(Xtr).any(1)
                Xtr, ytr = Xtr[keep], trg.y.values[keep]
            else:
                ytr = trg.y.values
            best = None
            for lam in LAMS:
                p = Probe(lam).fit(Xtr, ytr)
                a = auc(p.score(Xva), vag.y)
                if best is None or a > best[0]:
                    best = (a, lam, p)
            a_va, lam, p = best
            shuf = Probe(lam).fit(Xtr, rng.permutation(ytr))
            rows.append(dict(group=g, layer=li, lam=lam, auc_val=a_va, auc_test=auc(p.score(Xte), teg.y),
                             auc_val_shuffled=auc(shuf.score(Xva), vag.y), n_train=len(ytr), n_val=len(vag)))
            probes[(g, li)] = p
        print(g, "done", flush=True)
    A = pd.DataFrame(rows)
    A.to_csv(out / "probe_auc.csv", index=False)

    # ---- validation of each probe: calls on clean-erased (blur, grey), inpaint failures, inpaint clean
    def calls(g, li, uids):
        p = probes[(g, li)]
        return p.score(stack(acts, g, uids, li))

    thr = {}
    for (g, li), p in probes.items():
        vag = va[va.uid.isin(set(acts[g]))]
        s = p.score(stack(acts, g, vag.uid, li))
        cand = np.unique(s)
        j = [((s[vag.y.values == 1] >= t).mean() + (s[vag.y.values == 0] < t).mean() - 1, t) for t in cand]
        thr[(g, li)] = max(j)[1] if j else 0.0
    vrows = []
    none_units = S[S.cond == "none"]
    sets = {
        "clean_blur": none_units[(none_units.source == "erased") & (none_units.variant == "blur") & none_units.clean.fillna(False).astype(bool)],
        "clean_grey": none_units[(none_units.source == "erased") & (none_units.variant == "grey") & none_units.clean.fillna(False).astype(bool)],
        "inpaint_clean": none_units[(none_units.variant == "inpaint") & ~none_units.inp_fail.fillna(False).astype(bool) & (none_units.d1 != "yes")],
        "inpaint_still_visible": none_units[(none_units.variant == "inpaint") & none_units.inp_still_visible.fillna(False).astype(bool)],
        "present_orig": none_units[(none_units.source == "erased") & (none_units.variant == "orig")],
        "present_ctrlblur": none_units[(none_units.source == "erased") & (none_units.variant == "control")],
        "absent_ctrlblur": none_units[(none_units.source == "constructed") & (none_units.variant == "control")],
        "natural_absent": none_units[none_units.source == "natural_named"],
        "constructed_absent_clean": none_units[(none_units.source == "constructed") & (none_units.c1 != "present") & (none_units.c1 != "ambiguous")],
    }
    for (g, li), p in probes.items():
        for nm, d in sets.items():
            d = d[d.uid.isin(set(acts[g]))]
            if g == "box":
                d = d[d.n_box > 0]
            if len(d) == 0:
                continue
            for sp in ("val", "test", "all"):
                dd = d if sp == "all" else d[d.split == sp]
                if len(dd) == 0:
                    continue
                s = p.score(stack(acts, g, dd.uid, li))
                vrows.append(dict(group=g, layer=li, set=nm, split=sp, n=len(dd), frac_called_present=float((s >= thr[(g, li)]).mean())))
    V = pd.DataFrame(vrows)
    V.to_csv(out / "validation.csv", index=False)

    # ---- dark vs lost in captioned runs
    drows, irows = [], []
    for (src, var, cond) in TARGETS + CONTROLS:
        cap = S[(S.source == src) & (S.variant == var) & (S.cond == cond)]
        for _, r in cap.iterrows():
            u0 = key.get((r["item"], var, "none"))
            if u0 is None or u0 not in have:
                continue
            L0 = float(S.loc[S.uid == u0, "L"].iloc[0])
            irows.append(dict(uid=r.uid, u0=u0, item=r["item"], lccn=r.lccn, source=src, variant=var, cond=cond,
                              split=r.split, L0=L0, L1=r.L, shift=r.L - L0, clean=r.get("clean"), d1=r.get("d1"),
                              c1=r.get("c1")))
    I = pd.DataFrame(irows)
    if len(I) == 0:
        print("no captioned pairs"); return
    for (g, li), p in probes.items():
        if g in ("img", "box"):
            continue  # caption-invariant positions (see invariance check); no captioned acts stored
        s1 = p.score(stack(acts, g, I.uid, li))
        s0 = p.score(stack(acts, g, I.u0, li))
        I[f"s1_{g}_{li}"] = s1
        I[f"s0_{g}_{li}"] = s0
    I.to_csv(out / "item_calls.csv", index=False)
    json.dump({f"{g}:{li}": float(t) for (g, li), t in thr.items()}, open(out / "thresholds.json", "w"))
    torch.save({f"{g}:{li}": dict(w=p.w, b=p.b, mu=p.mu, sd=p.sd, lam=p.lam) for (g, li), p in probes.items()}, out / "probes.pt")
    print("wrote", out)


if __name__ == "__main__":
    main()
