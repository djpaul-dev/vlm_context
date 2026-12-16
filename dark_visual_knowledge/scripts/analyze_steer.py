"""Analyse steer.py output.

Per config (dir:layer:alpha), on one split:
  false push set   caption-free L0 < 0 and shift = L_base - L0 >= 2 (false captions only)
    rescue  = sum(L_base - L_steer) / sum(shift)            fraction of the push undone
    fix     = share of the flip set (push set with L_base > 0) with L_steer <= 0
  true captions    base L > 0
    broken  = share with L_steer <= 0                        cost: true yeses lost
    dL_true = mean(L_steer - L_base) over all true units
  side (caption-free runs, test only)
    flip_side = share whose sign of L changes; dL_side = mean change
  net = fix - broken                                         the pre-registered selection score (val)
L0 comes from the main extraction (scores*.jsonl). Bootstrap over photos (1000, seed 0) for test.

  --select  : val -> print the best config per dir by net and write steer/<name>/select.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import OUT_ROOT, W_ROOT, config  # noqa: E402


def load(name):
    """name may be a comma list of runs on the same units (e.g. 'val,val2'); configs are pooled."""
    names = name.split(",")
    d = W_ROOT / config.MODEL_SLUG / "steer" / names[0]
    rows = []
    for nm in names:
        rows += [json.loads(l) for p in sorted((W_ROOT / config.MODEL_SLUG / "steer" / nm).glob("steer*.jsonl"))
                 for l in open(p) if l.strip()]
    L0 = {}
    for p in sorted((OUT_ROOT / config.MODEL_SLUG / "main").glob("scores*.jsonl")):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                L0[r["uid"]] = r["L"]
    recs = []
    for r in rows:
        none_uid = f"{r['item']}|{r['variant']}|none"
        for k, v in r["L"].items():
            if k == "base":
                continue
            recs.append(dict(uid=r["uid"], lccn=r["item"].split("_")[0], kind=r["kind"], source=r["source"],
                             variant=r["variant"], cfg=k, L0=L0.get(none_uid, np.nan), Lb=r["L"]["base"], Ls=v))
    return pd.DataFrame(recs), d


def metrics(G):
    f = G[G.kind == "false"]
    push = f[(f.L0 < 0) & (f.Lb - f.L0 >= 2)]
    flip = push[push.Lb > 0]
    t = G[G.kind == "true"]
    tp = t[t.Lb > 0]
    s = G[G.kind.str.startswith("side")]
    out = dict(
        n_push=len(push), n_flip=len(flip), n_true=len(t),
        rescue=(push.Lb - push.Ls).sum() / (push.Lb - push.L0).sum() if len(push) else np.nan,
        fix=(flip.Ls <= 0).mean() if len(flip) else np.nan,
        broken=(tp.Ls <= 0).mean() if len(tp) else np.nan,
        dL_true=(t.Ls - t.Lb).mean() if len(t) else np.nan,
        dL_false=(f.Ls - f.Lb).mean() if len(f) else np.nan)
    out["net"] = out["fix"] - out["broken"]
    out["sel"] = out["dL_true"] - out["dL_false"]  # > 0: steering lowers false-caption L more than true-caption L
    if len(s):
        out["flip_side"] = (np.sign(s.Ls) != np.sign(s.Lb)).mean()
        out["dL_side"] = (s.Ls - s.Lb).mean()
        sp, sa = s[s.kind == "side_present"], s[s.kind == "side_absent"]
        out["yes_lost_side_present"] = ((sp.Lb > 0) & (sp.Ls <= 0)).sum() / max(1, (sp.Lb > 0).sum())
        out["yes_made_side_absent"] = ((sa.Lb <= 0) & (sa.Ls > 0)).sum() / max(1, (sa.Lb <= 0).sum())
        out["dL_side_present"], out["dL_side_absent"] = (sp.Ls - sp.Lb).mean(), (sa.Ls - sa.Lb).mean()
    return out


def boot(G, keys, n=1000, seed=0):
    """Photo-clustered bootstrap, vectorised: each resample = multinomial counts per photo, used as
    unit weights in the same ratio/mean formulas as metrics()."""
    rng = np.random.default_rng(seed)
    ph, pidx = np.unique(G.lccn.values, return_inverse=True)
    C = rng.multinomial(len(ph), np.full(len(ph), 1 / len(ph)), size=n)  # (n, n_photos)
    W = C[:, pidx].astype(float)  # (n, n_units)
    kind = np.asarray(G.kind.astype(str).tolist(), dtype=object)
    L0, Lb, Ls = G.L0.values, G.Lb.values, G.Ls.values
    f = kind == "false"
    push = f & (L0 < 0) & (Lb - L0 >= 2)
    flip = push & (Lb > 0)
    tp = (kind == "true") & (Lb > 0)
    side = np.array([k.startswith("side") for k in kind], dtype=bool)

    def wmean(mask, x):
        den = W[:, mask].sum(1)
        return np.where(den > 0, (W[:, mask] * x[mask]).sum(1) / np.maximum(den, 1e-9), np.nan)

    out = {}
    num = (W[:, push] * (Lb - Ls)[push]).sum(1)
    den = (W[:, push] * (Lb - L0)[push]).sum(1)
    vals = {"rescue": np.where(den > 0, num / np.maximum(den, 1e-9), np.nan),
            "fix": wmean(flip, (Ls <= 0).astype(float)),
            "broken": wmean(tp, (Ls <= 0).astype(float))}
    vals["net"] = vals["fix"] - vals["broken"]
    if side.any():
        vals["flip_side"] = wmean(side, (np.sign(Ls) != np.sign(Lb)).astype(float))
    for k in keys:
        if k in vals:
            out[k] = (np.nanpercentile(vals[k], 2.5), np.nanpercentile(vals[k], 97.5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="val")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--ci", action="store_true")
    args = ap.parse_args()
    D, d = load(args.name)
    print(f"[{config.MODEL_SLUG}] {args.name}: units={D.uid.nunique()} configs={D.cfg.nunique()}")
    rows = []
    for cfg, G in D.groupby("cfg"):
        dr, l, a = cfg.split(":")
        m = metrics(G)
        if args.ci:
            for k, (lo, hi) in boot(G, ["rescue", "fix", "broken", "net"] + (["flip_side"] if "flip_side" in m else [])).items():
                m[k + "_lo"], m[k + "_hi"] = lo, hi
        rows.append(dict(dir=dr, layer=int(l), alpha=float(a), **m))
    T = pd.DataFrame(rows).sort_values(["dir", "alpha", "layer"])
    T.to_csv(d / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(T.round(3).to_string(index=False))
    if args.select:
        sel = {}
        for dr in ("push", "conf"):
            S = T[T.dir == dr].sort_values(["net", "layer"], ascending=[False, True])
            if len(S):
                b = S.iloc[0]
                sel[dr] = dict(layer=int(b.layer), alpha=float(b.alpha), net=float(b.net), fix=float(b.fix),
                               broken=float(b.broken), rescue=float(b.rescue))
        # test-phase configs: each selected (dir, layer, alpha), 10 seeded random directions of the same norm
        # at that layer/alpha (null distribution), and an alpha dose-response for each selected layer.
        cf = []
        for dr, v in sel.items():
            l, al = v["layer"], v["alpha"]
            cf.append(f"{dr}:{l}:{al:g}")
            cf += [f"{'rand' if dr == 'push' else 'randc'}{k}:{l}:{al:g}" for k in range(1, 11)]
            cf += [f"{dr}:{l}:{x:g}" for x in (al / 4, al / 2, al * 1.5) if f"{dr}:{l}:{x:g}" not in cf]
        sel["test_configs"] = ",".join(dict.fromkeys(cf))
        json.dump(sel, open(d / "select.json", "w"), indent=1)
        print("SELECT", json.dumps(sel))


if __name__ == "__main__":
    main()
