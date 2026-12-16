"""Analyse pope_steer.py: POPE accuracy (caption-free) and false/true-caption yes-rates, per steering config.
Absent X + "There is a X." = false caption; present X + it = true caption. Bootstrap over questions (1000, seed 0)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import W_ROOT, config  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="adv"); a = ap.parse_args()
d = W_ROOT / config.MODEL_SLUG / "pope" / a.name
rows = [json.loads(l) for p in sorted(d.glob("pope*.jsonl")) for l in open(p) if l.strip()]
recs = [dict(qid=r["qid"], present=r["present"], cond=r["cond"], cfg=k, L=v) for r in rows for k, v in r["L"].items()]
D = pd.DataFrame(recs)
W = D.pivot_table(index=["qid", "present", "cfg"], columns="cond", values="L").reset_index()
rng = np.random.default_rng(0)
def stats(G):
    ab, pr = G[~G.present], G[G.present]
    return dict(acc_none=((G.none > 0) == G.present).mean(), yes_absent_none=(ab.none > 0).mean(), yes_present_none=(pr.none > 0).mean(),
                yes_absent_false_cap=(ab.asserted > 0).mean(), yes_present_true_cap=(pr.asserted > 0).mean(),
                acc_cap=((G.asserted > 0) == G.present).mean(), shift_absent=(ab.asserted - ab.none).mean())
out = []
for cfg, G in W.groupby("cfg"):
    m = stats(G); q = G.qid.unique(); gi = {k: np.where(G.qid.values == k)[0] for k in q}
    bs = [stats(G.iloc[np.concatenate([gi[k] for k in rng.choice(q, len(q))])]) for _ in range(1000)]
    for k in ("acc_none", "yes_absent_false_cap", "yes_present_true_cap", "acc_cap"):
        v = [b[k] for b in bs]; m[k + "_lo"], m[k + "_hi"] = np.percentile(v, 2.5), np.percentile(v, 97.5)
    out.append(dict(cfg=cfg, n=len(G), **m))
T = pd.DataFrame(out); T.to_csv(d / "summary.csv", index=False)
pd.set_option("display.width", 250); print(f"[{config.MODEL_SLUG}] POPE {a.name}"); print(T.round(3).to_string(index=False))
