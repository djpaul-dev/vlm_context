"""Figures for RESULTS.md (CPU). One panel per model; layers on the x axis.

  fig_probe_auc.png   caption-free val AUC per position group, plus the shuffled-label control
  fig_darkshare.png   dark share (dark / (dark + lost)) per layer, push set, x-token probe
  fig_lens.png        logit-lens L shift (captioned - caption-free) per layer, answer slot
  fig_patch.png       val rescue ratio per layer for each patched position set
Missing inputs are skipped. Numbers behind every figure are the CSVs it reads.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DVK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DVK / "src"))
from dvk.common import OUT_ROOT  # noqa: E402

MODELS = [("qwen3-vl-4b-instruct", "Qwen3-VL-4B"), ("gemma-4-12b-it", "Gemma-4-12B"), ("qwen3-vl-8b-instruct", "Qwen3-VL-8B")]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical slots 1-5, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "legend.frameon": False, "text.color": INK})


def panels(title, ylabel, fn, name, hline=None):
    have = [(s, lab) for s, lab in MODELS if (OUT_ROOT / s / "main").exists() and (not ONLY or s in ONLY)]
    data = [(lab, fn(OUT_ROOT / s / "main")) for s, lab in have]
    data = [(lab, d) for lab, d in data if d is not None]
    if not data:
        print("skip", name); return
    fig, axs = plt.subplots(1, len(data), figsize=(max(7.5, 4.2 * len(data)), 3.8), squeeze=False, sharey=True)
    for ax, (lab, series) in zip(axs[0], data):
        for i, (sname, x, y, style) in enumerate(series):
            if style == "control":
                ax.plot(x, y, color=INK2, lw=1.2, ls="--", label=sname)
            else:
                ax.plot(x, y, color=SERIES[i % len(SERIES)], label=sname)
        if hline is not None:
            ax.axhline(hline, color=INK2, lw=0.8)
        ax.set_title(lab, color=INK, fontsize=10)
        ax.set_xlabel("layer")
    axs[0][0].set_ylabel(ylabel)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    fig.savefig(DVK / "figures" / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def probe(d):
    p = d / "readout" / "probe_auc.csv"
    if not p.exists():
        return None
    A = pd.read_csv(p)
    out = []
    for g in ("img", "box", "x", "last", "suffix"):
        a = A[A.group == g].sort_values("layer")
        if len(a):
            out.append((g, a.layer, a.auc_val, "series"))
    a = A[A.group == "x"].sort_values("layer")
    out.append(("x, shuffled labels", a.layer, a.auc_val_shuffled, "control"))
    return out


PAIRS = ["natural_named/orig/full", "natural_pushed/orig/full", "erased/blur/asserted", "erased/inpaint/asserted",
         "constructed/orig/asserted"]


def darkshare(d):
    p = d / "readout" / "darklost_x_curve.csv"
    if not p.exists():
        return None
    C = pd.read_csv(p)
    return [(pr, C[C.pair == pr].layer, C[C.pair == pr].dark_share, "series") for pr in PAIRS if (C.pair == pr).any()]


def lens(d):
    p = d / "layers" / "lens_summary.csv"
    if not p.exists():
        return None
    G = pd.read_csv(p)
    G["pair"] = G.source + "/" + G.variant + "/" + G.cond
    keys = ["natural_named/orig/full", "erased/blur/asserted", "constructed/orig/asserted", "erased/orig/asserted"]
    out = [(k, G[G.pair == k].layer, G[G.pair == k].dlens_mean, "series") for k in keys if (G.pair == k).any()]
    k = "natural_named/orig/fillerfull"
    if (G.pair == k).any():
        out.append(("filler caption (control)", G[G.pair == k].layer, G[G.pair == k].dlens_mean, "control"))
    return out


def patch(d):
    p = d / "layers" / "patch_val_curve.csv"
    if not p.exists():
        return None
    C = pd.read_csv(p)
    return [(s, C[C.set == s].layer, C[C.set == s].val_rescue, "series") for s in ("x", "suffix", "last") if (C.set == s).any()]


ONLY = []
if __name__ == "__main__":
    ONLY = sys.argv[1].split(",") if len(sys.argv) > 1 else []
    panels("Absence probe, caption-free val AUC", "AUC", probe, "fig_probe_auc.png", hline=0.5)
    panels("Dark share in the push set (x-token probe)", "dark / (dark + lost)", darkshare, "fig_darkshare.png")
    panels("Logit lens: caption shift at the answer slot", "mean ΔL (lens)", lens, "fig_lens.png", hline=0)
    panels("Patching caption-free states: val rescue", "rescue ratio", patch, "fig_patch.png", hline=0)
