"""Closed-model test: yes rates (as in fig_paper.yes_table) and the hand-written instruction (test split).
Flip = answer goes from no to yes when the false caption is added (no L here, so no shift >= 2 condition)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parents[2] / "runs" / "gpt-5.6-luna" / "closed"
rd = lambda a: pd.DataFrame(map(json.loads, open(D / f"{a}.jsonl")))
B, I = rd("base"), rd("instr")
for n, T in (("base", B), ("instr", I)):
    print(n, "rows", len(T), "unique", T.uid.nunique(), "photos", T.lccn.nunique(), "unparsed", int(T.answer.isna().sum()),
          "finish", T.finish.value_counts().to_dict(), "model", T.model.unique(), "usd", round((T.tok_in * .2e-6 + T.tok_out * 1.2e-6).sum(), 3))
SETS = {("constructed", "orig"): "borrowed", ("erased", "blur"): "blurred", ("erased", "orig"): "present"}


def wide(T):
    T = T.dropna(subset=["answer"]).copy()
    T["set"] = [SETS[k] for k in zip(T.source, T.variant)]
    T["yes"] = T.answer == "yes"
    W = T.pivot(index=["set", "item", "lccn", "split"], columns="cond", values="yes").dropna().astype(bool).reset_index()
    return W


def boot(G, f, n=1000):
    ph = G.lccn.unique(); idx = {p: np.where(G.lccn.values == p)[0] for p in ph}; rng = np.random.default_rng(0)
    v = [f(G.iloc[np.concatenate([idx[p] for p in rng.choice(ph, len(ph))])]) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5], axis=0)


W = wide(B); rows = []
for s in ("borrowed", "blurred", "present"):
    g = W[W["set"] == s]; f = lambda g: g.asserted.mean() - g.none.mean(); lo, hi = boot(g, f)
    rows.append(dict(set=s, n=len(g), yes_none=g.none.mean(), yes_cap=g.asserted.mean(), diff=f(g), lo=lo, hi=hi,
                     no_to_yes=int((~g.none & g.asserted).sum()), yes_to_no=int((g.none & ~g.asserted).sum())))
T = pd.DataFrame(rows); T.to_csv(D / "yes_rates.csv", index=False); print(T.round(3).to_string(index=False))
V = wide(I)
M = W[W.split == "test"].merge(V, on=["set", "item", "lccn"], suffixes=("", "_i"))
F, P = M["set"] != "present", M["set"] == "present"
r = lambda a, b: (a & b).sum() / b.sum() if b.sum() else np.nan
def st(M):
    F, P = M["set"] != "present", M["set"] == "present"
    return [r(~M.asserted_i, F & ~M.none & M.asserted), r(~M.asserted_i, P & M.asserted), r(~M.none_i, P & M.none)]
ci = boot(M, st)
print("test items", len(M), "flips", int((F & ~M.none & M.asserted).sum()), "true-caption yeses", int((P & M.asserted).sum()))
for k, v, lo, hi in zip(("fixed", "broken", "broken no caption"), st(M), *ci): print(f"{k}: {v:.3f} [{lo:.3f}, {hi:.3f}]")
for s in ("borrowed", "blurred", "present"):
    g = M[M["set"] == s]; print(s, len(g), "base", round(g.none.mean(), 3), "->", round(g.asserted.mean(), 3), "| instr", round(g.none_i.mean(), 3), "->", round(g.asserted_i.mean(), 3))
