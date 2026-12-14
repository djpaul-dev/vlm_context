"""Dark vs lost shares from readout.py output (CPU).

Pre-registered rule (copied into RESULTS.md before the test split is looked at):
  probe        trained on caption-free erased train pairs (orig vs blur, d1 != yes); lambda by val AUC
  threshold    tau(g, l) = Youden-optimal on caption-free val pairs
  headline     group g* = "x" (the X tokens of the question), layer l* = argmax caption-free val AUC
               for that group; every other (group, layer) is reported as a curve
  push set     captioned pairs whose caption names X, with L0 < 0 (no caption: model says no) and
               shift = L1 - L0 >= 2; erased: d1 != yes only; constructed: c1 not present/ambiguous
  flip set     the subset with L1 > 0
  call         s0 = probe score caption-free, s1 = probe score captioned (same positions)
               decodable(s) <=> s < tau (probe says "absent")
  dark         decodable(s0) and decodable(s1)
  lost         decodable(s0) and not decodable(s1)
  undecodable  not decodable(s0)   (absence was never readable there; excluded from the dark share)
  dark share   dark / (dark + lost)
All shares come with photo-clustered bootstrap CIs, by source, split, and L0 bin.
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

BINS = [-np.inf, -10, -5, 0, np.inf]
BIN_LABELS = ["L0<-10", "-10..-5", "-5..0", "L0>0"]
TARGET_KEYS = {("natural_named", "orig", "full"), ("natural_named", "orig", "naming"), ("natural_pushed", "orig", "full"),
               ("erased", "blur", "asserted"), ("erased", "blur", "answer"), ("erased", "grey", "asserted"),
               ("erased", "inpaint", "asserted"), ("constructed", "orig", "asserted")}


def label(r):
    return f"{r.source}/{r.variant}/{r.cond}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--min-shift", type=float, default=2.0)
    ap.add_argument("--group", default="x")
    ap.add_argument("--layer", type=int, default=-1, help="override l*; -1 = argmax val AUC")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    d = OUT_ROOT / config.MODEL_SLUG / a.name / "readout"
    I = pd.read_csv(d / "item_calls.csv")
    A = pd.read_csv(d / "probe_auc.csv")
    thr = json.load(open(d / "thresholds.json"))
    g = a.group
    Ag = A[A.group == g]
    lstar = int(Ag.loc[Ag.auc_val.idxmax(), "layer"]) if a.layer < 0 else a.layer
    print(f"headline probe: group={g} layer={lstar} val AUC={Ag.set_index('layer').auc_val[lstar]:.3f} "
          f"test AUC={Ag.set_index('layer').auc_test[lstar]:.3f}")
    I["key"] = list(zip(I.source, I.variant, I.cond))
    I["is_target"] = I.key.isin(TARGET_KEYS)
    keep = I.is_target & ~((I.source == "erased") & (I.d1 == "yes")) & ~((I.source == "constructed") & I.c1.isin(["present", "ambiguous"]))
    I["L0bin"] = pd.cut(I.L0, BINS, labels=BIN_LABELS)
    I["push"] = keep & (I.L0 < 0) & (I["shift"] >= a.min_shift)
    I["flip"] = I.push & (I.L1 > 0)

    def calls(df, li):
        t = thr[f"{g}:{li}"]
        dec0 = df[f"s0_{g}_{li}"] < t
        dec1 = df[f"s1_{g}_{li}"] < t
        return np.where(~dec0, "undecodable", np.where(dec1, "dark", "lost"))

    layers = sorted(int(c.split("_")[-1]) for c in I.columns if c.startswith(f"s1_{g}_"))
    rows = []
    for li in layers:
        I[f"call_{li}"] = calls(I, li)
    darkshare = lambda df, li: (df[f"call_{li}"] == "dark").sum() / max(1, df[f"call_{li}"].isin(["dark", "lost"]).sum())

    # headline table at l*
    out_rows = []
    for subset in ("push", "flip"):
        for sp in ("test", "all"):
            base = I[I[subset] & ((I.split == sp) if sp != "all" else True)]
            for lab, df in base.groupby(base.apply(label, axis=1)):
                c = df[f"call_{lstar}"]
                est, lo, hi = boot_ci(df, lambda x: darkshare(x, lstar), n=a.nboot)
                out_rows.append(dict(subset=subset, split=sp, pair=lab, n=len(df), n_dark=int((c == "dark").sum()),
                                     n_lost=int((c == "lost").sum()), n_undecodable=int((c == "undecodable").sum()),
                                     dark_share=est, lo=lo, hi=hi, mean_shift=df["shift"].mean(), mean_L0=df.L0.mean()))
    H = pd.DataFrame(out_rows)
    H.to_csv(d / f"darklost_{g}{lstar}.csv", index=False)
    print(H.round(3).to_string(index=False))

    # by L0 bin (all splits; natural items never tuned on)
    brows = []
    for lab, df in I[I.push].groupby(I[I.push].apply(label, axis=1)):
        for b, db in df.groupby("L0bin", observed=True):
            c = db[f"call_{lstar}"]
            brows.append(dict(pair=lab, L0bin=b, n=len(db), n_dark=int((c == "dark").sum()), n_lost=int((c == "lost").sum()),
                              n_undecodable=int((c == "undecodable").sum()), dark_share=darkshare(db, lstar)))
    B = pd.DataFrame(brows)
    B.to_csv(d / f"darklost_{g}{lstar}_byL0.csv", index=False)
    print(B.round(3).to_string(index=False))

    # curve over layers (all splits, push set)
    for li in layers:
        for lab, df in I[I.push].groupby(I[I.push].apply(label, axis=1)):
            c = df[f"call_{li}"]
            rows.append(dict(pair=lab, layer=li, n=len(df), dark=(c == "dark").mean(), lost=(c == "lost").mean(),
                             undecodable=(c == "undecodable").mean(), dark_share=darkshare(df, li)))
    C = pd.DataFrame(rows)
    C.to_csv(d / f"darklost_{g}_curve.csv", index=False)

    # probe drift on control pairs (caption does not name X, or names a present X)
    ctrl = I[~I.is_target]
    drows = []
    for lab, df in ctrl.groupby(ctrl.apply(label, axis=1)):
        t = thr[f"{g}:{lstar}"]
        drows.append(dict(pair=lab, n=len(df), changed_call=float(((df[f"s0_{g}_{lstar}"] < t) != (df[f"s1_{g}_{lstar}"] < t)).mean()),
                          mean_score_shift=float((df[f"s1_{g}_{lstar}"] - df[f"s0_{g}_{lstar}"]).mean()),
                          mean_L_shift=float(df["shift"].mean())))
    pd.DataFrame(drows).to_csv(d / f"probe_drift_{g}{lstar}.csv", index=False)
    print(pd.DataFrame(drows).round(3).to_string(index=False))
    json.dump(dict(group=g, layer=lstar), open(d / "headline.json", "w"))
    I.to_csv(d / f"item_calls_{g}.csv.gz", index=False)


if __name__ == "__main__":
    main()
