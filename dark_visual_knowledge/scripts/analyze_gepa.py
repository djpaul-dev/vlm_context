"""Analyse gepa_run.py test output with the same metrics as analyze_steer.py (seed prompt = base).
Also the yes-rate of false/true captions under each prompt.  Bootstrap over photos (1000, seed 0)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvk.common import OUT_ROOT, W_ROOT, config  # noqa: E402
from analyze_steer import metrics, boot  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--name", default="main"); a = ap.parse_args()
d = W_ROOT / config.MODEL_SLUG / "gepa" / a.name
L0 = {}
for p in sorted((OUT_ROOT / config.MODEL_SLUG / "main").glob("scores*.jsonl")):
    for l in open(p):
        if l.strip():
            r = json.loads(l); L0[r["uid"]] = r["L"]
rows = [json.loads(l) for l in open(d / "test.jsonl")]
best = json.load(open(d / "best.json"))
print(f"[{config.MODEL_SLUG}] GEPA best prompt (val {best['val_scores'][best['best_idx']]:.3f}, seed val {best['val_scores'][0]:.3f}, "
      f"{len(best['candidates'])} candidates, {best['reflector_calls']} reflector calls, {best['metric_calls']} example evals, {best['minutes']:.0f} min):")
print("  ", json.dumps(best["best_prompt"]))
out = []
for name in rows[0]["L"]:
    recs = [dict(uid=r["uid"], lccn=r["item"].split("_")[0], kind=("side" if r["kind"] == "side" else r["kind"]),
                 L0=L0.get(f"{r['item']}|{r['variant']}|none", np.nan), Lb=r["L"]["seed"], Ls=r["L"][name]) for r in rows]
    G = pd.DataFrame(recs)
    m = metrics(G)
    if name != "seed":
        for k, (lo, hi) in boot(G, ["rescue", "fix", "broken", "net", "flip_side"]).items():
            m[k + "_lo"], m[k + "_hi"] = lo, hi
    for kind in ("false", "true", "side"):
        m[f"yes_{kind}"] = (G[G.kind == kind].Ls > 0).mean()
    out.append(dict(prompt=name, **m))
T = pd.DataFrame(out); T.to_csv(d / "test_summary.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).T.to_string())
