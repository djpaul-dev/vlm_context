"""Switch-off test: no->yes flips with the false caption next to flips of the SAME items without a caption (twin).
Only items answered 'no' in both base runs. Photo bootstrap (1000, seed 0) for the difference. Writes runs/late_twin.csv."""
import csv, glob, json
from pathlib import Path
import numpy as np
RUNS = Path(__file__).resolve().parents[2] / "runs"
W = [("gemma-4-12b-it", "groups", "mlp:29-35"), ("gemma-4-12b-it", "layers", "mlp:29"), ("gemma-4-12b-it", "layers", "mlp:32"),
     ("gemma-4-e4b-it", "layers", "attn:24"), ("gemma-4-e4b-it", "layers", "attn:29"),
     ("qwen3-vl-8b-instruct", "groups", "mlp:18-21"), ("qwen3-vl-8b-instruct", "groups", "attn:18-21"),
     ("qwen3-vl-4b-instruct", "layers", "mlp:24"), ("qwen3-vl-4b-instruct", "groups", "mlp:18-21"), ("qwen3-vl-4b-instruct", "groups", "attn:18-21")]
g = RUNS / "internvl3-8b-hf" / "latecheck" / "groups" / "summary.csv"
if g.exists():
    W += [("internvl3-8b-hf", "groups", r["cfg"]) for r in csv.DictReader(open(g))]
out = []
for m, d, cfg in W:
    R = [json.loads(l) for p in glob.glob(str(RUNS / m / "latecheck" / d / "late*.jsonl")) for l in open(p) if l.strip()]
    tw = {(r["item"], r["variant"]): r["L"] for r in R if r["kind"].startswith("none")}
    X = [(r["item"].split("_")[0], r["L"], tw[(r["item"], r["variant"])]) for r in R if r["kind"] == "false" and (r["item"], r["variant"]) in tw]
    X = [x for x in X if x[1]["base"] <= 0 and x[2]["base"] <= 0]
    f = np.array([x[1][cfg] > 0 for x in X], float); t = np.array([x[2][cfg] > 0 for x in X], float)
    c = np.array([(x[1][cfg] - x[1]["base"]) - (x[2][cfg] - x[2]["base"]) for x in X])
    ph = np.array([x[0] for x in X]); u = np.unique(ph); ix = {p: np.where(ph == p)[0] for p in u}; rng = np.random.default_rng(0)
    bs = []
    for _ in range(1000):
        k = np.concatenate([ix[p] for p in rng.choice(u, len(u))]); bs.append(f[k].mean() - t[k].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append(dict(model=m, cfg=cfg, n=len(X), flip_false=round(f.mean(), 3), flip_twin=round(t.mean(), 3), diff=round(f.mean() - t.mean(), 3), lo=round(lo, 3), hi=round(hi, 3), check_same_items=round(c.mean(), 2)))
    print(out[-1])
w = csv.DictWriter(open(RUNS / "late_twin.csv", "w"), out[0].keys()); w.writeheader(); w.writerows(out)
