"""fig_steer.png: steering on TEST. x = true-caption yeses lost (broken), y = share of the false-caption
push undone (rescue). Coloured: each direction's alpha dose-response at its selected layer (marker size
grows with alpha). Grey: the 10 seeded same-norm random directions per selected config (null).
One panel per model with a test summary. Numbers: runs/<model>/steer/test/summary.csv."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DVK = Path(__file__).resolve().parents[2]
MODELS = [("qwen3-vl-4b-instruct", "Qwen3-VL-4B"), ("qwen3-vl-8b-instruct", "Qwen3-VL-8B"), ("gemma-4-12b-it", "Gemma-4-12B"),
          ("gemma-4-e4b-it", "Gemma-4-E4B")]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "text.color": INK})
have = [(s, lab) for s, lab in MODELS if (DVK / "runs" / s / "steer" / "test" / "summary.csv").exists()]
fig, axs = plt.subplots(1, len(have), figsize=(max(6.4, 4.4 * len(have)), 4.0), squeeze=False, sharey=True)
for ax, (s, lab) in zip(axs[0], have):
    T = pd.read_csv(DVK / "runs" / s / "steer" / "test" / "summary.csv")
    R = T[T.dir.str.startswith("rand")]
    ax.scatter(R.broken, R.rescue, s=18, color="#b5b5b5", zorder=2, label="random, same norm (10 per config)")
    real = T[~T.dir.str.startswith("rand")]
    nconf = 0
    for (d, l), G in real.groupby(["dir", "layer"]):
        G = G.sort_values("alpha")
        # colour follows the direction (push orange, first conf blue, second conf green), not plotting order
        if d == "push":
            c = SERIES[1]
        else:
            c = SERIES[0] if nconf == 0 else SERIES[2]
            nconf += 1
        ax.plot(G.broken, G.rescue, color=c, lw=2, zorder=3)
        ax.scatter(G.broken, G.rescue, s=12 + 6 * G.alpha.rank().values ** 1.6, color=c, edgecolor="white", linewidth=1.5, zorder=4,
                   label=f"{d} direction, layer {l} (α {', '.join(f'{a:g}' for a in G.alpha)})")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title(lab, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("true-caption yeses lost (broken)")
    ax.set_xlim(-0.02, 1.04)
ax0 = axs[0][0]
ax0.set_ylabel("false-caption push undone (rescue)")
for ax in axs[0]:
    ax.legend(loc="lower right", fontsize=7)
fig.suptitle("Steering on test photos (fixed direction subtracted at the question tokens)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
out = DVK / "figures" / "fig_steer.png"
fig.savefig(out, dpi=160)
print("wrote", out, [h[0] for h in have])
