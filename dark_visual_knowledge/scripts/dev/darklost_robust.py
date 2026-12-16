"""Step 3: how robust is the dark share to probe choices? (No hand labels: probe-side variations only.)

Same push set and call rule as analyze_darklost.py, varying one choice at a time:
  headline         x tokens at l* (val-best)
  group            suffix / last at their own val-best layer
  layer            l*-4, l*-2, l*+2, l*+4, and the last layer (x tokens)
  threshold        tau +/- 1 and +/- 2 probe-logit units (x, l*)  (higher tau -> more 'absent' calls)
  bluronly         probe trained on orig-vs-blur only (readout_bluronly), x tokens, its own val-best layer
Pairs: constructed/orig/asserted, erased/blur/asserted, erased/blur/answer, natural_named/orig/full (all splits pooled).
Photo-clustered bootstrap CI (1000, seed 0).  Output: <model>/main/readout/darklost_robust.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dvk.common import OUT_ROOT, W_ROOT, config  # noqa: E402

PAIRS = ["constructed/orig/asserted", "erased/blur/asserted", "erased/blur/answer", "natural_named/orig/full"]


def push_set(I):
    I = I.copy()
    I["pair"] = I.source + "/" + I.variant + "/" + I.cond
    keep = I.pair.isin(PAIRS) & ~((I.source == "erased") & (I.d1 == "yes")) & \
        ~((I.source == "constructed") & I.c1.isin(["present", "ambiguous"]))
    return I[keep & (I.L0 < 0) & (I["shift"] >= 2)]


def share(df, g, li, t):
    d0 = df[f"s0_{g}_{li}"].values < t
    d1 = df[f"s1_{g}_{li}"].values < t
    dark = (d0 & d1).sum()
    lost = (d0 & ~d1).sum()
    return dark / max(1, dark + lost), dark, lost, (~d0).sum()


def boot(df, g, li, t, n=1000):
    rng = np.random.default_rng(0)
    ph = df.lccn.unique()
    idx = {p: np.where(df.lccn.values == p)[0] for p in ph}
    v = []
    for _ in range(n):
        k = np.concatenate([idx[p] for p in rng.choice(ph, len(ph))])
        s, dk, ls, _ = share(df.iloc[k], g, li, t)
        if dk + ls:
            v.append(s)
    return np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)


def best_layer(A, g):
    Ag = A[A.group == g]
    return int(Ag.loc[Ag.auc_val.idxmax(), "layer"])


def main():
    base = OUT_ROOT / config.MODEL_SLUG / "main"
    rows = []
    for probe in ("readout", "readout_bluronly"):
        d = base / probe
        if not (d / "item_calls.csv").exists():
            continue
        I = push_set(pd.read_csv(d / "item_calls.csv"))
        A = pd.read_csv(d / "probe_auc.csv")
        thr = json.load(open(d / "thresholds.json"))
        nL = 1 + max(int(c.split("_")[-1]) for c in I.columns if c.startswith("s1_x_"))
        ls = best_layer(A, "x")
        variants = []
        if probe == "readout":
            variants.append(("headline", "x", ls, 0.0))
            for g in ("suffix", "last"):
                variants.append((f"group={g}", g, best_layer(A, g), 0.0))
            for dl in (-4, -2, 2, 4):
                if 0 <= ls + dl < nL:
                    variants.append((f"layer=l*{dl:+d}", "x", ls + dl, 0.0))
            variants.append(("layer=last", "x", nL - 1, 0.0))
            for dt in (-2, -1, 1, 2):
                variants.append((f"tau{dt:+d}", "x", ls, float(dt)))
        else:
            variants.append(("bluronly", "x", ls, 0.0))
        for name, g, li, dt in variants:
            t = thr[f"{g}:{li}"] + dt
            for pair, df in I.groupby("pair"):
                s, dk, lo_, und = share(df, g, li, t)
                lo, hi = boot(df, g, li, t)
                rows.append(dict(variant=name, group=g, layer=li, pair=pair, n=len(df), dark=int(dk), lost=int(lo_),
                                 undecodable=int(und), dark_share=s, lo=lo, hi=hi,
                                 auc_val=float(A[(A.group == g) & (A.layer == li)].auc_val.iloc[0])))
    # threshold-free: how far the caption moves the probe score toward 'present', per push item
    #   moved = (s1 - s0) / (m_present - s0), m_present = median caption-free score of visible-object
    #   (erased/orig) rows at that (group, layer). 0 = absence reading untouched, 1 = looks like present.
    Iall = pd.read_csv(base / "readout" / "item_calls.csv")
    I = push_set(Iall)
    A = pd.read_csv(base / "readout" / "probe_auc.csv")
    pres = Iall[(Iall.source == "erased") & (Iall.variant == "orig")].drop_duplicates("u0")
    for g in ("x", "suffix", "last"):
        li = best_layer(A, g)
        mp = pres[f"s0_{g}_{li}"].median()
        for pair, df in I.groupby("pair"):
            den = mp - df[f"s0_{g}_{li}"]
            ok = den > 0.5
            mv = ((df[f"s1_{g}_{li}"] - df[f"s0_{g}_{li}"]) / den)[ok]
            rng = np.random.default_rng(0)
            ph = df[ok].lccn.unique()
            idx = {p: np.where(df[ok].lccn.values == p)[0] for p in ph}
            bs = [np.median(mv.values[np.concatenate([idx[p] for p in rng.choice(ph, len(ph))])]) for _ in range(1000)]
            rows.append(dict(variant=f"moved_median[{g}]", group=g, layer=li, pair=pair, n=int(ok.sum()),
                             dark_share=float(np.median(mv)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                             auc_val=float(A[(A.group == g) & (A.layer == li)].auc_val.iloc[0])))
    R = pd.DataFrame(rows)
    w = W_ROOT / config.MODEL_SLUG / "robust"
    w.mkdir(parents=True, exist_ok=True)
    R.to_csv(w / "darklost_robust.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"[{config.MODEL_SLUG}]")
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
