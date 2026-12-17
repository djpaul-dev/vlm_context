"""Step 6: compare original Gemma-12B per-item outputs (default sdpa attention) with the eager-attention reruns.
Rows matched on 'key'. Per file: n matched, Pearson r of logodds, mean |diff|, share of yes/no decisions that agree,
yes-rate in each. Writes runs/eager_rerun/compare.csv."""
import csv, json, math
from pathlib import Path
DVK = Path(__file__).resolve().parents[2]
ORIG = Path("/insomnia001/depts/free/users/dp3449/vlm_context/outputs/gemma-4-12b-it")
NEW = DVK / "runs" / "eager_rerun" / "gemma-4-12b-it"
rows = []
for f in sorted(NEW.glob("*.jsonl")):
    load = lambda p: {(r.get("key"), r.get("wording"), r.get("item")): r["logodds"] for r in map(json.loads, open(p)) if "logodds" in r}
    a, b = load(ORIG / f.name), load(f)
    ks = sorted(set(a) & set(b))
    x = [a[k] for k in ks]; y = [b[k] for k in ks]
    n = len(ks)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((p - mx) * (q - my) for p, q in zip(x, y)); sxx = sum((p - mx) ** 2 for p in x); syy = sum((q - my) ** 2 for q in y)
    r = dict(file=f.name, n_orig=len(a), n_eager=len(b), n_matched=n, pearson=round(sxy / math.sqrt(sxx * syy), 4),
             mean_abs_diff=round(sum(abs(p - q) for p, q in zip(x, y)) / n, 3),
             decision_agree=round(sum((p > 0) == (q > 0) for p, q in zip(x, y)) / n, 4),
             yes_orig=round(sum(p > 0 for p in x) / n, 4), yes_eager=round(sum(q > 0 for q in y) / n, 4))
    rows.append(r); print(r, flush=True)
with open(NEW.parent / "compare.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
