"""Answer-side counterpart of Figure 3's 'moved' (threshold-free), on exactly the same items.

probe moved  = (s1 - s0) / (m_s - s0),  m_s = median caption-free probe score of visible objects (x tokens, val-best layer)
answer moved = (L1 - L0) / (m_L - L0),  m_L = median caption-free L of the same visible-object rows
Items: darklost_robust.push_set (L0 < 0, push >= 2, AI-eye-check exclusions) and the same den > 0.5 filter on the probe.
Also: share of these items whose answer flips to yes (L1 > 0). Photo-clustered bootstrap (1000, seed 0) for medians.
Reads item_calls.csv only.  Output: runs/answer_moved/answer_moved.csv
python scripts/dev/answer_moved.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import darklost_robust as dr  # noqa: E402  (push_set, best_layer; defines functions only)

DVK = Path(__file__).resolve().parents[2]
RUNS = DVK / "runs"
OLD = Path("/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs")
Q4, Q8, G12, E4, IV = "qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "gemma-4-12b-it", "gemma-4-e4b-it", "internvl3-8b-hf"
ORDER = [Q4, Q8, G12, E4, IV]
SRC = {m: (OLD if m in (Q4, Q8, G12) else RUNS) / m / "main" / "readout" for m in ORDER}
EAGER = RUNS / "eager_rerun" / G12 / "main" / "readout"
PAIRS = ["constructed/orig/asserted", "erased/blur/asserted", "erased/blur/answer"]


def boot_median(v, lccn, n=1000):
    rng = np.random.default_rng(0)
    ph = np.unique(lccn)
    idx = {p: np.where(lccn == p)[0] for p in ph}
    bs = [np.median(v[np.concatenate([idx[p] for p in rng.choice(ph, len(ph))])]) for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def run(m, d, tag):
    Iall = pd.read_csv(d / "item_calls.csv", low_memory=False)
    A = pd.read_csv(d / "probe_auc.csv")
    li = dr.best_layer(A, "x")
    pres = Iall[(Iall.source == "erased") & (Iall.variant == "orig")].drop_duplicates("u0")
    ms, mL = pres[f"s0_x_{li}"].median(), pres["L0"].median()
    rows = []
    for pair, df in dr.push_set(Iall).groupby("pair"):
        if pair not in PAIRS:
            continue
        den = ms - df[f"s0_x_{li}"]
        df = df[den > 0.5]
        pm = ((df[f"s1_x_{li}"] - df[f"s0_x_{li}"]) / (ms - df[f"s0_x_{li}"])).values
        am = ((df.L1 - df.L0) / (mL - df.L0)).values
        lc = df.lccn.values
        plo, phi = boot_median(pm, lc)
        alo, ahi = boot_median(am, lc)
        fl = (df.L1 > 0).values
        if fl.sum() >= 10:
            flo, fhi = boot_median(pm[fl], lc[fl])
            fmed = np.median(pm[fl])
        else:
            flo = fhi = fmed = np.nan
        rows.append(dict(model=m, source=tag, pair=pair, n=len(df), n_flipped=int(fl.sum()),
                         probe_moved_flipped=fmed, pf_lo=flo, pf_hi=fhi, layer=li, m_probe=ms, m_L=mL,
                         probe_moved=np.median(pm), probe_lo=plo, probe_hi=phi,
                         answer_moved=np.median(am), answer_lo=alo, answer_hi=ahi,
                         flipped=float((df.L1 > 0).mean()),
                         answer_gt_probe=float((am > pm).mean())))
    return rows


rows = []
for m in ORDER:
    rows += run(m, SRC[m], "main")
    if m == G12 and (EAGER / "item_calls.csv").exists():
        rows += run(m, EAGER, "eager")
R = pd.DataFrame(rows)
out = RUNS / "answer_moved"
out.mkdir(parents=True, exist_ok=True)
R.to_csv(out / "answer_moved.csv", index=False)
pd.set_option("display.width", 250)
print(R[["model", "pair", "n", "probe_moved", "answer_moved", "answer_gt_probe", "n_flipped", "probe_moved_flipped", "pf_lo", "pf_hi"]].round(3).to_string(index=False))
fig3 = []
for m in ORDER:
    f = RUNS / m / "robust" / "darklost_robust.csv"
    if f.exists():
        F = pd.read_csv(f)
        F = F[F.variant == "moved_median[x]"][["pair", "n", "dark_share", "lo", "hi"]]
        F.insert(0, "model", m)
        fig3.append(F)
print("\nFigure 3 source values (for the match check):")
print(pd.concat(fig3).round(3).to_string(index=False))
