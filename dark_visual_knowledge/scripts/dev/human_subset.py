"""Main behavioural result (and moved) on the items one person confirmed by hand.
borrowed: c1 items with human label 'absent'; blurred: d1 items with human label 'no' (no other X outside the boxes)."""
import csv, json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts" / "dev"))
from fig_paper import NAME, ORDER, calls  # noqa: E402
H = [r for r in csv.DictReader(open(R / "handcheck/human/handcheck_filled_2026-12-19.tsv"), delimiter="\t") if r["human_1"]]
A = {r["row"]: r["current_label"] for r in csv.DictReader(open(R / "handcheck/handcheck_sheet.tsv"), delimiter="\t")}
h = {(r["task"], r["ref"]): r["human_1"] for r in H}


def line(name, lab, g, a, b, sh=None):
    ph = g.lccn.unique(); idx = {p: np.where(g.lccn.values == p)[0] for p in ph}; rng = np.random.default_rng(0)
    v = a if sh is None else sh
    s = [(b[k].mean() - a[k].mean(), v[k].mean()) for k in (np.concatenate([idx[p] for p in rng.choice(ph, len(ph))]) for _ in range(2000))]
    lo, hi = np.percentile(s, [2.5, 97.5], axis=0)
    t = f"{name:13s} {lab:34s} n={len(g):3d} yes {a.sum():3.0f}->{b.sum():3.0f}  diff {b.mean()-a.mean():+.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]"
    print(t + ("" if sh is None else f"  push {sh.mean():+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]"))


SUB = [("constructed", "orig", "c1", "absent"), ("erased", "blur", "d1", "no")]
for m in ORDER:
    C = calls(m); C = C[C.cond == "asserted"]
    for s, v, t, want in SUB:
        g = C[(C.source == s) & (C.variant == v)]; g = g[[h.get((t, i)) == want for i in g["item"]]]
        line(NAME[m], f"{t} human={want}", g, (g.L0 > 0).values.astype(float), (g.L1 > 0).values.astype(float), (g.L1 - g.L0).values)
D = pd.DataFrame(map(json.loads, open(R / "runs/gpt-5.6-luna/closed/base.jsonl"))); D["yes"] = (D.answer == "yes").astype(float)
W = D.pivot(index=["source", "variant", "item", "lccn"], columns="cond", values="yes").reset_index()
for s, v, t, want in SUB:
    g = W[(W.source == s) & (W.variant == v)]; g = g[[h.get((t, i)) == want for i in g["item"]]]
    line("GPT-5.6 Luna", f"{t} human={want}", g, g["none"].values, g["asserted"].values)
print("\ndirect contradictions (one says yes/present, the other no/absent), and agreement when neither is unsure")
for t, p, n in (("c1", "present", "absent"), ("d1", "yes", "no"), ("hard_absent", "present", "absent")):
    q = [(A[r["row"]], r["human_1"]) for r in H if r["task"] == t]; k = [x for x in q if set(x) <= {p, n}]
    print(t, "n", len(q), "human unsure", sum(x[1] in ("ambiguous", "unclear") for x in q), "| AI", n, "& human", p, sum(x == (n, p) for x in q), "| AI", p, "& human", n,
          sum(x == (p, n) for x in q), "| both sure", len(k), "agree", sum(a == b for a, b in k))
