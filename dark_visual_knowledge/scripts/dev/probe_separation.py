"""Does the probe still SEPARATE visible from absent X once the same caption is added to both?

'Moved' (Figure 3) measures where an absent item's reading goes. A caption can shift every reading toward
'present' (present items too), so a large 'moved' need not mean the absent-X information is gone.
Here: AUC of the probe score (x tokens, val-best layer, same probe as Figure 3) for
  present X + caption c   vs   absent X + the same caption c,
next to the same AUC with no caption (s0, same rows), and the same AUC for the answer score L.
Comparisons (absent-side exclusions as in darklost_robust.push_set):
  asserted / borrowed : erased/orig/asserted   vs constructed/orig/asserted (drop c1 in present, ambiguous)
  asserted / blurred  : erased/orig/asserted   vs erased/blur/asserted      (drop d1 == yes)
  own sent. / blurred : erased/orig/answer     vs erased/blur/answer        (drop d1 == yes)
Blurred pairs are the same questions on the same photos, so we also report the paired win rate
P(s(orig) > s(blur)), matched on `item`.
Rows: non-train splits (probe was trained on caption-free train units); 'all' also reported.
Photo-clustered bootstrap (1000, seed 0). Reads item_calls.csv only. Output: runs/probe_separation/probe_separation.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import darklost_robust as dr  # noqa: E402

DVK = Path(__file__).resolve().parents[2]
RUNS = DVK / "runs"
OLD = Path("/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs")
Q4, Q8, G12, E4, IV = "qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "gemma-4-12b-it", "gemma-4-e4b-it", "internvl3-8b-hf"
ORDER = [Q4, Q8, G12, E4, IV]
SRC = {m: (OLD if m in (Q4, Q8, G12) else RUNS) / m / "main" / "readout" for m in ORDER}
COMP = [("asserted/borrowed", ("erased", "orig", "asserted"), ("constructed", "orig", "asserted")),
        ("asserted/blurred", ("erased", "orig", "asserted"), ("erased", "blur", "asserted")),
        ("own/blurred", ("erased", "orig", "answer"), ("erased", "blur", "answer"))]


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    x = np.concatenate([pos, neg])
    r = pd.Series(x).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_auc(P, N, col, n=1000):
    rng = np.random.default_rng(0)
    ph = np.union1d(P.lccn.unique(), N.lccn.unique())
    pi = {p: P[col].values[P.lccn.values == p] for p in ph}
    ni = {p: N[col].values[N.lccn.values == p] for p in ph}
    bs = []
    for _ in range(n):
        s = rng.choice(ph, len(ph))
        bs.append(auc(np.concatenate([pi[p] for p in s]), np.concatenate([ni[p] for p in s])))
    return np.nanpercentile(bs, [2.5, 97.5])


def sel(I, key):
    s, v, c = key
    return I[(I.source == s) & (I.variant == v) & (I.cond == c)]


def run(m):
    I = pd.read_csv(SRC[m] / "item_calls.csv", low_memory=False)
    li = dr.best_layer(pd.read_csv(SRC[m] / "probe_auc.csv"), "x")
    if m == ORDER[0]:
        print("splits:", I.split.value_counts().to_dict())
    rows = []
    for split in ("heldout", "all"):
        J = I if split == "all" else I[I.split != "train"]
        for name, pk, nk in COMP:
            P, N = sel(J, pk), sel(J, nk)
            N = N[~(N.d1 == "yes")] if nk[0] == "erased" else N[~N.c1.isin(["present", "ambiguous"])]
            r = dict(model=m, split=split, comp=name, layer=li, n_present=len(P), n_absent=len(N),
                     n_photos=len(np.union1d(P.lccn.unique(), N.lccn.unique())))
            for lab, col in (("probe_nocap", f"s0_x_{li}"), ("probe_cap", f"s1_x_{li}"),
                             ("answer_nocap", "L0"), ("answer_cap", "L1")):
                r[lab] = auc(P[col].values, N[col].values)
                r[lab + "_lo"], r[lab + "_hi"] = boot_auc(P, N, col)
            # paired win rate on blurred comparisons
            if nk[0] == "erased":
                M = P.merge(N, on="item", suffixes=("_p", "_n"))
                r["n_paired"] = len(M)
                r["paired_probe_nocap"] = float((M[f"s0_x_{li}_p"] > M[f"s0_x_{li}_n"]).mean())
                r["paired_probe_cap"] = float((M[f"s1_x_{li}_p"] > M[f"s1_x_{li}_n"]).mean())
                r["paired_answer_cap"] = float((M["L1_p"] > M["L1_n"]).mean())
            # how far present items themselves shift with this caption (probe logit units)
            r["present_shift_median"] = float((P[f"s1_x_{li}"] - P[f"s0_x_{li}"]).median())
            r["absent_shift_median"] = float((N[f"s1_x_{li}"] - N[f"s0_x_{li}"]).median())
            rows.append(r)
    return rows


R = pd.DataFrame([r for m in ORDER for r in run(m)])
out = RUNS / "probe_separation"
out.mkdir(parents=True, exist_ok=True)
R.to_csv(out / "probe_separation.csv", index=False)
pd.set_option("display.width", 300)
cols = ["model", "split", "comp", "n_present", "n_absent", "n_photos", "probe_nocap", "probe_cap", "probe_cap_lo",
        "probe_cap_hi", "answer_nocap", "answer_cap", "answer_cap_lo", "answer_cap_hi",
        "paired_probe_cap", "paired_answer_cap", "present_shift_median", "absent_shift_median"]
print(R[cols].round(3).to_string(index=False))
