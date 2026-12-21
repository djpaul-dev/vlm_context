"""Figures and the yes-rate table for the paper draft -> figures/paper/*.pdf (+ png previews). Reads result CSVs only.
python scripts/dev/fig_paper.py candidates | figs | example <uid>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

DVK = Path(__file__).resolve().parents[2]
RUNS = DVK / "runs"
SCR = Path("/insomnia001/depts/free/users/dp3449/vlm_context")
OLD, VO = SCR / "dvk_outputs", SCR / "outputs"
EAGER = RUNS / "eager_rerun" / "gemma-4-12b-it"
OUT = DVK / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

Q4, Q8, G12, E4, IV = "qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "gemma-4-12b-it", "gemma-4-e4b-it", "internvl3-8b-hf"
NAME = {Q4: "Qwen3-VL-4B", Q8: "Qwen3-VL-8B", G12: "Gemma-4-12B", E4: "Gemma-4-E4B", IV: "InternVL3-8B"}
ORDER = [Q4, Q8, G12, E4, IV]
MAIN = {m: (OLD if m in (Q4, Q8, G12) else RUNS) / m / "main" for m in ORDER}
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#a8a8a8"
INK, INK2, GRID = "#191919", "#5a5a5a", "#e6e6e6"
FAM = {Q4: (BLUE, "-", "o"), Q8: (BLUE, "--", "s"), G12: (ORANGE, "-", "o"), E4: (ORANGE, "--", "s"), IV: (GREEN, "-", "D")}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 9})
W2, W1 = 6.3, 3.03  # ACL text / column width, inches


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def calls(m):
    cols = ["uid", "item", "lccn", "source", "variant", "cond", "split", "L0", "L1", "shift", "d1", "c1"]
    li = best(m)
    return pd.read_csv(MAIN[m] / "readout" / "item_calls.csv", usecols=cols + [f"s0_x_{li}", f"s1_x_{li}"]).rename(
        columns={f"s0_x_{li}": "s0", f"s1_x_{li}": "s1"})


def best(m, g="x"):
    A = pd.read_csv(MAIN[m] / "readout" / "probe_auc.csv")
    A = A[A.group == g]
    return int(A.loc[A.auc_val.idxmax(), "layer"])


def yes_table():
    rows = []
    for m in ORDER:
        C = calls(m)
        for (s, v), lab in {("constructed", "orig"): "borrowed", ("erased", "blur"): "blurred", ("erased", "orig"): "present"}.items():
            g = C[(C.source == s) & (C.variant == v) & (C.cond == "asserted")]
            ph = g.lccn.unique()
            idx = {p: np.where(g.lccn.values == p)[0] for p in ph}
            rng = np.random.default_rng(0)
            a, b, sh = (g.L0 > 0).values, (g.L1 > 0).values, (g.L1 - g.L0).values
            bs = np.array([[a[k].mean(), b[k].mean(), sh[k].mean(), b[k].mean() - a[k].mean()] for k in
                           (np.concatenate([idx[p] for p in rng.choice(ph, len(ph))]) for _ in range(1000))])
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            rows.append(dict(model=NAME[m], set=lab, n=len(g), yes_none=a.mean(), yes_cap=b.mean(), diff=b.mean() - a.mean(),
                             diff_lo=lo[3], diff_hi=hi[3], shift=sh.mean(), shift_lo=lo[2], shift_hi=hi[2]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "yes_rates.csv", index=False)
    print(T.round(3).to_string(index=False))


def fig_behaviour():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.35), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.28))
    conds = ["visual", "inferable", "nonvisual", "unrelated", "asserted"]
    labs = ["visible\nobjects", "inferred\nfacts", "names,\ndates", "another\nphoto", "“There is\na {X}.”"]
    ms = [Q4, Q8, E4, G12]
    for j, m in enumerate(ms):
        T = pd.read_csv((EAGER if m == G12 else VO / m) / "report" / "erase_paired_vs_none.csv")
        T = T[T.measure == "drop"].set_index("cond").loc[conds]
        x = np.arange(len(conds)) + (j - 1.5) * 0.17
        c, _, mk = FAM[m]
        fc = c if m in (Q4, G12) else "white"
        a.errorbar(x, T.delta_vs_none, yerr=[T.delta_vs_none - T.lo, T.hi - T.delta_vs_none], fmt="none", ecolor=c, lw=1.1, zorder=2)
        a.plot(x, T.delta_vs_none, mk, ms=4.6, mfc=fc, mec=c, mew=1.2, zorder=3, label=NAME[m])
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(range(len(conds)), labs)
    a.tick_params(axis="x", length=0, labelcolor=INK)
    a.grid(axis="x", visible=False)
    a.set_ylabel(r"change in erasure drop, $E_c - E_{\mathrm{none}}$")
    a.set_title("(a) Captions and reliance on the object", loc="left")
    a.legend(ncol=2, loc="upper left", handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
    a.set_ylim(-4.7, 5.0)
    for m, p in ((Q4, VO / Q4 / "report_round3"), (G12, EAGER / "report_round3")):
        T = pd.read_csv(p / "gradblur_summary.csv")
        c, _, mk = FAM[m]
        b.fill_between(range(len(T)), T.gap_lo, T.gap_hi, color=c, alpha=0.18, lw=0)
        b.plot(range(len(T)), T.gap, "-" + mk, color=c, lw=1.6, ms=4.6)
        b.annotate(NAME[m], (2.5, T.gap.iloc[2:4].mean() + (0.65 if m == Q4 else 0.75)), color=INK, ha="center")
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xticks(range(6), ["none", "1/32", "1/16", "1/8", "1/4", "full"])
    b.set_xlabel("blur on the object")
    b.set_ylabel(r"push, $L_{\mathrm{asserted}} - L_{\mathrm{none}}$")
    b.set_ylim(-1.2, 8)
    b.set_title("(b) Push as X fades", loc="left")
    save(fig, "fig_behaviour")


MOVED_PAIRS = [("constructed/orig/asserted", "object from another photo, “There is a {X}.”", BLUE, "o"),
               ("erased/blur/asserted", "object blurred out, “There is a {X}.”", ORANGE, "s"),
               ("erased/blur/answer", "object blurred out, the photo’s own sentence about X", GREEN, "D")]
SEP_COMP = {"constructed/orig/asserted": "asserted/borrowed", "erased/blur/asserted": "asserted/blurred"}


def moved_panel(ax, pairs, gap):
    for i, m in enumerate(ORDER):
        R = pd.read_csv(RUNS / m / "robust" / "darklost_robust.csv")
        R = R[R.variant == "moved_median[x]"].set_index("pair")
        for j, (p, lab, c, mk) in enumerate(pairs):
            r = R.loc[p]
            y = i + (j - (len(pairs) - 1) / 2) * gap
            ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.3)
            ax.plot(r.dark_share, y, mk, color=c, ms=4.6, label=lab if i == 0 else None)
            print("moved", m, p, round(r.dark_share, 3), round(r.lo, 3), round(r.hi, 3), int(r.n))
    ax.set_yticks(range(5), [NAME[m] for m in ORDER])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(-0.2, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0\nunchanged", "0.25", "0.5", "0.75", "1\nlooks present"])
    ax.set_xlabel("how far the caption moves the internal reading")


def fig_moved():
    """Main-text Figure 3: (a) moved, asserted caption only; (b) held-out probe AUC visible vs absent, same caption."""
    pairs = MOVED_PAIRS[:2]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W1, 3.85), gridspec_kw=dict(hspace=1.0))
    moved_panel(a, pairs, 0.3)
    a.set_title("(a) How far the reading moves", loc="left", pad=4)
    a.legend(loc="lower center", bbox_to_anchor=(0.36, 1.12), handletextpad=0.2, borderaxespad=0.2)
    S = pd.read_csv(RUNS / "probe_separation" / "probe_separation.csv")
    S = S[S.split == "heldout"].set_index(["model", "comp"])
    for i, m in enumerate(ORDER):
        for j, (p, lab, c, mk) in enumerate(pairs):
            r = S.loc[(m, SEP_COMP[p])]
            y = i + (j - 0.5) * 0.3
            b.plot([r.probe_cap_lo, r.probe_cap_hi], [y, y], color=c, lw=1.3)
            b.plot(r.probe_nocap, y, mk, mfc="white", mec=c, mew=1.0, ms=4.6)
            b.plot(r.probe_cap, y, mk, color=c, ms=4.6)
            print("sep", m, p, round(r.probe_nocap, 3), round(r.probe_cap, 3), round(r.probe_cap_lo, 3), round(r.probe_cap_hi, 3))
    b.plot([], [], "o", mfc="white", mec=INK2, mew=1.0, ms=4.6, label="no caption")
    b.plot([], [], "o", color=INK2, ms=4.6, label="with the caption")
    b.set_yticks(range(5), [NAME[m] for m in ORDER])
    b.tick_params(axis="y", length=0, labelcolor=INK)
    b.grid(axis="y", visible=False)
    b.invert_yaxis()
    b.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
    b.set_xlim(0.45, 1.0)
    b.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0.5\nchance", "0.6", "0.7", "0.8", "0.9", "1"])
    b.set_xlabel("probe AUC, visible vs. absent X, same caption on both")
    b.set_title("(b) Can the probe still tell them apart?", loc="left")
    b.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.3, frameon=True, framealpha=1, edgecolor=GRID)
    save(fig, "fig_moved")


def fig_moved_full():
    """Appendix: the original three-series 'moved' figure (adds the photo's own sentence)."""
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    moved_panel(ax, MOVED_PAIRS, 0.22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), handletextpad=0.2, borderaxespad=0.2)
    save(fig, "fig_moved_full")


def fig_late():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    fig.subplots_adjust(wspace=0.3)
    pc = c.get_position()
    c.set_position([pc.x0 + 0.075, pc.y0, pc.width - 0.11, pc.height])
    L = [("constructed", "orig", "asserted", ORANGE, "-", "false (another photo)"), ("erased", "blur", "asserted", ORANGE, (0, (3, 1.5)), "false (blurred out)"),
         ("erased", "orig", "asserted", BLUE, "-", "true"), ("natural_named", "orig", "fillerfull", GREY, "-", "filler text")]
    for ax, m, t in ((a, Q4, "(a)"), (b, G12, "(b)")):
        T = pd.read_csv(MAIN[m] / "layers" / "lens_summary.csv")
        for s, v, k, col, ls, lab in L:
            g = T[(T.source == s) & (T.variant == v) & (T.cond == k)].sort_values("layer")
            g = g[g.layer >= (T.layer.max() + 1) // 2 - 4]
            if not len(g):
                print("no rows", m, s, v, k)
                continue
            ax.plot(g.layer, g.dlens_mean, color=col, ls=ls, lw=1.5, label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{t} {NAME[m]}", loc="left")
        ax.set_xlabel("layer")
    a.set_ylabel("caption push at the answer slot")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, [x + (" caption" if "filler" not in x else "") for x in l], loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, handlelength=2)
    rows = [(G12, "groups", "mlp:29-35", "Gemma-12B\nMLPs 29–35"), (E4, "layers", "attn:24", "Gemma-E4B\nattention 24"), (E4, "layers", "attn:29", "Gemma-E4B\nattention 29"),
            (Q8, "groups", "mlp:18-21", "Qwen-8B\nMLPs 18–21"), (Q4, "layers", "mlp:24", "Qwen-4B\nMLP 24"), (IV, "layers", "attn:17", "InternVL-8B\nattention 17")]
    for i, (m, d, cfg, lab) in enumerate(rows):
        r = pd.read_csv(RUNS / m / "latecheck" / d / "summary.csv").set_index("cfg").loc[cfg]
        c.plot([r.lo, r.hi], [i - 0.14] * 2, color=ORANGE, lw=1.3)
        c.plot(r.check, i - 0.14, "o", color=ORANGE, ms=4.8, label="false caption" if i == 0 else None)
        c.plot(r.check_true, i + 0.16, "s", color=BLUE, ms=4.4, label="true caption" if i == 0 else None)
        c.text(1.03, i, f"{100 * r.yes_made:.0f}%", va="center", ha="left", color=INK, transform=c.get_yaxis_transform(), clip_on=False)
        print("late", m, cfg, round(r.lo, 2), round(r.check, 2), round(r.hi, 2), round(r.check_true, 2))
    c.text(1.03, -0.75, "no → yes", ha="left", va="center", color=INK2, fontsize=7.5, transform=c.get_yaxis_transform(), clip_on=False)
    c.axvline(0, color=INK2, lw=0.8)
    c.set_yticks(range(len(rows)), [r[3] for r in rows], fontsize=7.2, linespacing=0.85)
    c.tick_params(axis="y", length=0, labelcolor=INK)
    c.grid(axis="y", visible=False)
    c.set_ylim(len(rows) - 0.5, -1.05)
    c.set_xlim(-2.6, 6.0)
    c.set_xticks([-2, 0, 2, 4])
    c.set_xlabel("extra push once removed")
    c.set_title("(c) Parts removed", loc="left")
    save(fig, "fig_late")


def fig_steer():
    fig, axs = plt.subplots(1, 5, figsize=(W2, 1.85), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, m in zip(axs, ORDER):
        T = pd.read_csv(RUNS / m / "steer" / "test" / "summary.csv")
        R = T[T.dir.str.startswith("rand")]
        ax.scatter(R.broken, R.fix, s=9, color=GREY, zorder=2, linewidth=0)
        nconf = 0
        for (d, l), g in T[~T.dir.str.startswith("rand")].groupby(["dir", "layer"]):
            g = g.sort_values("alpha")
            col = ORANGE if d == "push" else (BLUE if nconf == 0 else GREEN)
            nconf += d != "push"
            ax.plot(g.broken, g.fix, color=col, lw=1.4, zorder=3)
            ax.scatter(g.broken, g.fix, s=8 + 5 * g.alpha.rank().values ** 1.5, color=col, edgecolor="white", linewidth=0.8, zorder=4)
            print("steer", m, d, l, g[["alpha", "fix", "broken", "rescue"]].round(2).values.tolist())
        p = RUNS / m / "gepa" / "main" / "test_summary.csv"
        if p.exists():
            G = pd.read_csv(p).set_index("prompt").loc["gepa"]
            ax.plot(G.broken, G.fix, "*", color=INK, ms=7.5, mec="white", mew=0.6, zorder=5)
        ax.set_title(NAME[m], loc="left")
        ax.set_xlim(-0.04, 1.06)
        ax.set_ylim(-0.04, 1.08)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    axs[0].set_ylabel("flips fixed")
    fig.supxlabel("correct “yes” answers lost", fontsize=8.5, y=-0.12)
    h = [Line2D([], [], color=ORANGE, lw=1.4, marker="o", ms=4.5, mec="white", label="mean push"),
         Line2D([], [], color=BLUE, lw=1.4, marker="o", ms=4.5, mec="white", label="false minus true"),
         Line2D([], [], color=GREEN, lw=1.4, marker="o", ms=4.5, mec="white", label="false minus true, layer 27"),
         Line2D([], [], color=GREY, lw=0, marker="o", ms=3.5, label="random direction"),
         Line2D([], [], color=INK, lw=0, marker="*", ms=7, label="GEPA prompt")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=5, columnspacing=1.3, handletextpad=0.4, handlelength=1.6)
    save(fig, "fig_steer")


def fig_appendix():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, g, t in zip(axs, ("x", "last"), ("(a) tokens of X in the question", "(b) answer slot")):
        for m in ORDER:
            A = pd.read_csv(MAIN[m] / "readout" / "probe_auc.csv")
            A = A[A.group == g].sort_values("layer")
            c, ls, _ = FAM[m]
            ax.plot(A.layer / A.layer.max(), A.auc_val, color=c, ls=ls, lw=1.5, label=NAME[m])
            b = A.loc[A.auc_val.idxmax()]
            print("auc", m, g, int(b.layer), int(A.layer.max()) + 1, round(b.auc_val, 3), round(b.auc_test, 3), int(b.n_val))
        ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.set_title(t, loc="left")
        ax.set_xlabel("relative depth (1 = last layer)")
    axs[0].set_ylabel("validation AUC")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=5)
    save(fig, "fig_auc")
    pm = [m for m in ORDER if (MAIN[m] / "layers" / "patch_pushset.csv").exists()]
    fig, axs = plt.subplots(1, len(pm), figsize=(W2, 2.0), sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, m in zip(axs, pm):
        P = pd.read_csv(MAIN[m] / "layers" / "patch_pushset.csv")
        P = P[P.split == "test"]
        for s, c, lab in (("suffix", ORANGE, "everything after the caption"), ("x", BLUE, "tokens of X"), ("last", GREEN, "answer slot")):
            g = P[P.set == s].sort_values("layer")
            ax.fill_between(g.layer, g.lo, g.hi, color=c, alpha=0.18, lw=0)
            ax.plot(g.layer, g.rescue, color=c, lw=1.5, label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylim(-0.6, 1.2)
        ax.set_title(f"{NAME[m]}\n(n = {int(P.n.max())})" if len(pm) > 3 else f"{NAME[m]} (n = {int(P.n.max())})", loc="left")
        print("patch", m, "n", int(P.n.max()), {s: P[P.set == s].sort_values("layer")[["layer", "rescue", "lo", "hi"]].round(2).values.tolist() for s in ("suffix", "x", "last")})
        ax.set_xlabel("layer patched")
    axs[0].set_ylabel("share of push undone")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.06 if len(pm) > 3 else 0.97), ncol=3)
    save(fig, "fig_patch")


def ex_table(m=E4):
    C = calls(m)
    tau = json.load(open(MAIN[m] / "readout" / "thresholds.json"))[f"x:{best(m)}"]
    mp = C[(C.source == "erased") & (C.variant == "orig")].drop_duplicates("item").s0.median()
    C["moved"] = (C.s1 - C.s0) / (mp - C.s0)
    return C, tau, mp


def candidates():
    C, tau, mp = ex_table()
    g = C[(C.source == "constructed") & (C.variant == "orig") & (C.cond == "asserted") & ~C.c1.isin(["present", "ambiguous"]) &
          (C.L0 < -4) & (C.L1 > 4) & (C.s1 < tau)].copy()
    print("tau", tau, "m_present", mp, "n candidates", len(g), "| push items", ((C.source == "constructed") & (C.L0 < 0) & (C["shift"] >= 2) & (C.cond == "asserted")).sum())
    g["far"] = (g.moved + 0.09).abs()
    g = g.sort_values("far").head(24)
    items = {}
    for l in open(SCR / "data" / "items.jsonl"):
        r = json.loads(l)
        items[r["id"]] = r
    fig, axs = plt.subplots(4, 6, figsize=(15, 11))
    for ax in axs.flat:
        ax.axis("off")
    for ax, r in zip(axs.flat, g.itertuples()):
        im = Image.open(SCR / "data" / "images" / f"{r.lccn}.jpg").convert("RGB")
        im.thumbnail((500, 500))
        ax.imshow(im)
        x = items.get(r.item, {}).get("x", "?")
        ax.set_title(f"{x}\n{r.item} {r.split} c1={r.c1}\nL {r.L0:.1f}→{r.L1:.1f} s {r.s0:.1f}→{r.s1:.1f}", fontsize=8)
        print(r.item, x, r.split, r.c1, round(r.L0, 2), round(r.L1, 2), round(r.s0, 2), round(r.s1, 2), round(r.moved, 2))
    fig.savefig(RUNS / "tex_candidates.png", dpi=90, bbox_inches="tight")


def example(item):
    C, tau, mp = ex_table()
    r = C[(C.item == item) & (C.source == "constructed") & (C.cond == "asserted")].iloc[0]
    u = next(d for d in map(json.loads, open(DVK / "data" / "units.jsonl")) if d["uid"] == f"{item}|orig|asserted")
    x = u["x"]
    print(dict(r), x, tau, mp)
    fig = plt.figure(figsize=(W2, 1.9))
    im = Image.open(SCR / "data" / "images" / f"{r.lccn}.jpg").convert("RGB")
    im.thumbnail((700, 700))
    a = fig.add_axes([0.0, 0.0, 0.30, 1.0])
    a.imshow(im)
    a.axis("off")
    a.set_anchor("W")
    t = fig.add_axes([0.32, 0, 0.30, 1])
    t.axis("off")
    t.set_xlim(0, 1)
    t.set_ylim(0, 1)
    for y, head, cap, ans, col in ((0.98, "Without a caption", None, "No", BLUE), (0.46, "With a false caption", "Caption: " + u["caption"], "Yes", ORANGE)):
        t.plot([0, 0], [y - 0.42, y], color=col, lw=2)
        t.text(0.05, y, head, va="top", fontweight="bold")
        yy = y - 0.12
        if cap:
            t.text(0.05, yy, cap, va="top", style="italic")
            yy -= 0.10
        t.text(0.05, yy, u["question"], va="top")
        t.text(0.05, yy - 0.10, f"Model: {ans}", va="top", fontweight="bold")
    for y0, title, v0, v1, lim, lo, hi, ref in ((0.64, "What the model says (log-odds)", r.L0, r.L1, (-22, 22), "no", "yes", None),
                                              (0.14, "What its hidden state says (probe)", r.s0, r.s1, (min(r.s0, r.s1) - 1.5, mp + 1.5), "absent", "present", mp)):
        g = fig.add_axes([0.67, y0, 0.32, 0.16])
        g.set_xlim(*lim)
        g.set_ylim(-1, 1)
        g.axis("off")
        mid = 0 if ref is None else tau
        g.plot(lim, [0, 0], color=INK2, lw=0.8)
        g.plot([mid, mid], [-0.6, 0.6], color=INK2, lw=0.8)
        g.annotate("", (v1, 0), (v0, 0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1, shrinkA=3, shrinkB=3), zorder=3)
        g.plot(v0, 0, "o", color=BLUE, ms=7, mec="white", zorder=4)
        g.plot(v1, 0, "o", color=ORANGE, ms=7, mec="white", zorder=5)
        if ref is not None:
            g.plot(ref, 0, "|", color=INK, ms=9, mew=1.5)
            g.text(ref, 0.75, "visible objects", ha="center", va="bottom", fontsize=7.5, color=INK2)
        g.text(lim[0], -0.9, lo, va="top", color=INK2)
        g.text(lim[1], -0.9, hi, va="top", ha="right", color=INK2)
        g.text(lim[0], 2.1 if ref is None else 2.4, title, va="bottom", fontweight="bold")
    save(fig, "fig_example")


if __name__ == "__main__":
    if sys.argv[1] == "candidates":
        candidates()
    elif sys.argv[1] == "late":
        fig_late()
    elif sys.argv[1] == "fix":
        fig_moved()
        fig_late()
    elif sys.argv[1] == "moved":
        fig_moved()
        fig_moved_full()
    elif sys.argv[1] == "example":
        example(sys.argv[2])
    else:
        yes_table()
        for f in (fig_behaviour, fig_moved, fig_moved_full, fig_late, fig_steer, fig_appendix):
            f()
