"""Step 6: diff the original Gemma-12B report tables (sdpa) against the same tables recomputed from eager reruns.
For each summary/paired CSV in both: rows aligned by position (same scripts, same items); report the largest absolute
difference per numeric column and print the two tables side by side for the summaries. -> runs/eager_rerun/report_diff.txt"""
from pathlib import Path
import pandas as pd
DVK = Path(__file__).resolve().parents[2]
O = Path("/insomnia001/depts/free/users/dp3449/vlm_context/outputs/gemma-4-12b-it")
E = DVK / "runs" / "eager_rerun" / "gemma-4-12b-it"
out = []
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for rep in ("report", "report_round3"):
    for f in sorted((E / rep).glob("*.csv")):
        if "per_item" in f.name or not (O / rep / f.name).exists():
            continue
        a, b = pd.read_csv(O / rep / f.name), pd.read_csv(E / rep / f.name)
        if a.shape != b.shape:
            out.append(f"== {rep}/{f.name}: SHAPE DIFFERS {a.shape} vs {b.shape}"); continue
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
        d = (a[num] - b[num]).abs().max().sort_values(ascending=False)
        out.append(f"== {rep}/{f.name}  rows={len(a)}  max|diff| by column: " + ", ".join(f"{k}={v:.3g}" for k, v in d.head(6).items()))
        if "summary" in f.name or "paired" in f.name:
            out.append("-- original (sdpa)\n" + a.to_string(max_rows=40)); out.append("-- eager\n" + b.to_string(max_rows=40))
txt = "\n".join(out)
(E.parent / "report_diff.txt").write_text(txt)
print(txt)
