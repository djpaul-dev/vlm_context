"""One table across models (run analyze.py for each model first):  <scratch>/outputs/compare_models.csv
and compare_models_fig.png. Columns: text-only push of each caption (mean L, no image) and, on the
matched erase items, the erase drop per caption and how much each caption shrinks it versus no caption.
Usage: python scripts/compare_models.py [slug ...]   (default: every outputs/<model>/report)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analyze as A  # noqa: E402
from vlm_context import config  # noqa: E402

ORDER = ["qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "gemma-4-e4b-it", "gemma-4-12b-it"]
NAME = {"qwen3-vl-4b-instruct": "Qwen3-VL-4B", "qwen3-vl-8b-instruct": "Qwen3-VL-8B",
        "gemma-4-e4b-it": "Gemma-4-E4B", "gemma-4-12b-it": "Gemma-4-12B"}


def main():
    root = config.SCRATCH / "outputs"
    slugs = sys.argv[1:] or [s for s in ORDER if (root / s / "report" / "erase_summary.csv").exists()]
    rows = []
    for s in slugs:
        rep = root / s / "report"
        e = pd.read_csv(rep / "erase_summary.csv").set_index("cond")
        t = pd.read_csv(rep / "textonly_summary.csv")
        for c in e.index:
            r = dict(model=NAME.get(s, s), cond=c, n=e.loc[c, "n_items"],
                     drop=e.loc[c, "drop"], drop_lo=e.loc[c, "drop_lo"], drop_hi=e.loc[c, "drop_hi"],
                     shrink_vs_none=e.loc["none", "drop"] - e.loc[c, "drop"],
                     reliance=e.loc[c, "reliance_vs_nocaption"], still_yes=e.loc[c, "frac_still_yes_after_erase"],
                     absent_yes=e.loc[c, "absent_frac_yes"])
            for k in ("present", "absent"):
                v = t[(t.cond == c) & (t.kind == k)]["mean"]
                r[f"textonly_{k}"] = v.iloc[0] if len(v) else np.nan
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(root / "compare_models.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [c for c in config.CONDITIONS if c in d.cond.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, m in enumerate(d.model.unique()):
        g = d[d.model == m].set_index("cond").reindex(conds)
        x = np.arange(len(conds)) + (k - 1.5) * 0.18
        axes[0].errorbar(x, g["drop"], yerr=[g["drop"] - g.drop_lo, g.drop_hi - g["drop"]], fmt="o", ms=4, capsize=2,
                         color=A.SLOTS[k], label=m)
        axes[1].plot(np.arange(len(conds)), g["textonly_present"] - g.loc["none", "textonly_present"], "-o", ms=4,
                     color=A.SLOTS[k], label=m)
    for ax, yl, ti in ((axes[0], "erase drop  L(orig) − L(erased)", "Erasing the object (matched items)"),
                       (axes[1], "text-only L(caption) − L(no caption), present X", "Caption push with no image")):
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([A.LABEL[c] for c in conds], fontsize=7)
        ax.set_ylabel(yl, color=A.TEXT, fontsize=9); A.style(ax); ax.set_title(ti, color=A.TEXT, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(root / "compare_models_fig.png", dpi=160); plt.close(fig)
    print("->", root / "compare_models.csv")


if __name__ == "__main__":
    main()
