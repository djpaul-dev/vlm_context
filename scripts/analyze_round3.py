"""Round-3 tables and figures for one model:  <out>/report_round3/.

Sections (each skipped when its input file is missing):
  length      existing erase.jsonl: does a caption's token length predict how much it shrinks the drop?
  filler      erase_filler.jsonl: neutral filler at 25/50/100/200 tokens and at each photo's
              non-visual caption length, against the real captions
  gradblur    object blur at six strengths, with and without 'There is a X.'
  globalblur  whole-image blur at six strengths ending in blank grey, present and absent
  edits       blur (erase.jsonl) vs flat grey (grey.jsonl) vs inpaint (inpaint.jsonl) on the matched
              items, with their random-region controls; split by the D1 eye check
  pih_clean   false-caption table without the absent questions whose X the C1 eye check found in the photo
  hardabsent  caption-supported absent objects (named / pushed), with the image, with and without caption

All numbers are log-odds L (positive = leans yes); CIs are 95% photo-clustered bootstraps.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analyze as A  # noqa: E402
from vlm_context import config, data, extra  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EYE = REPO / "eyecheck"
REAL = ["visual", "inferable", "unrelated", "nonvisual"]
FILL = ["filler25", "filler50", "filler100", "filler200", "fillernv"]
FLABEL = {"filler25": "filler 25", "filler50": "filler 50", "filler100": "filler 100",
          "filler200": "filler 200", "fillernv": "filler, non-visual length"}


def ci(df, col):
    m, lo, hi, n = A.boot_ci(df, col)
    return dict(mean=m, lo=lo, hi=hi, n=n)


def verdicts(name):
    p = EYE / f"{name}_verdicts.tsv"
    if not p.exists():
        return {}
    rows = [l.split("\t") for l in p.read_text().splitlines()[1:] if l.strip()]
    return {r[0]: r[1] for r in rows}


def wide(df, idx=("item", "lccn", "kind"), col="variant"):
    return df.pivot_table(index=list(idx) + ["cond"], columns=col, values="logodds").reset_index()


def drops(out, exp):
    """Per present item x caption: drop = L(orig) - L(erased); reduction = drop(none) - drop(cond)."""
    df = A.load(out, exp)
    if df.empty:
        return pd.DataFrame()
    w = wide(df)
    w = w[w.kind == "present"].dropna(subset=["orig", "erased"]).copy()
    w["drop"] = w["orig"] - w["erased"]
    base = w[w.cond == "none"].set_index("item")["drop"]
    w = w[w.item.isin(base.index)]
    w["drop_none"] = w.item.map(base)
    w["reduction"] = w["drop_none"] - w["drop"]
    return w


# ---------------------------------------------------------------- length (existing scores)
def length(out, rep, plt, tok, items):
    w = drops(out, "erase")
    if w.empty:
        return
    cap = {(it["id"], c): t for it in items for c, t in it["captions"].items() if t}
    w = w[w.cond.isin(REAL + ["answer"])].copy()
    w["n_tok"] = [A_ntok(tok, cap.get((i, c), "")) for i, c in zip(w.item, w.cond)]
    w.to_csv(rep / "length_per_item.csv", index=False)
    rows = []
    for c, g in w.groupby("cond"):
        r = dict(cond=c, n=len(g), median_tokens=g.n_tok.median(), **{f"reduction_{k}": v for k, v in ci(g, "reduction").items() if k != "n"})
        r["spearman_len_vs_reduction"] = g.n_tok.rank().corr(g.reduction.rank())
        r["slope_per_10_tokens"], r["slope_lo"], r["slope_hi"] = slope_ci(g, "n_tok", "reduction", 10)
        rows.append(r)
    pooled = w[w.cond.isin(REAL)].copy()
    # within-photo-item, across its captions: demean by item so photo difficulty drops out
    pooled["red_c"] = pooled.reduction - pooled.groupby("item").reduction.transform("mean")
    pooled["len_c"] = pooled.n_tok - pooled.groupby("item").n_tok.transform("mean")
    s, lo, hi = slope_ci(pooled, "len_c", "red_c", 10)
    rows.append(dict(cond="pooled 4 real captions, within item", n=len(pooled), slope_per_10_tokens=s, slope_lo=lo,
                     slope_hi=hi, spearman_len_vs_reduction=pooled.len_c.rank().corr(pooled.red_c.rank())))
    t = pd.DataFrame(rows)
    t.to_csv(rep / "length_summary.csv", index=False)
    print("\nLENGTH: reduction of the erase drop vs caption token length (existing erase scores)\n",
          t.round(3).to_string(index=False))
    pooled["len_bin"] = pd.qcut(pooled.n_tok, 4, duplicates="drop")
    b = pooled.groupby("len_bin", observed=True).agg(n=("item", "size"), tokens=("n_tok", "median"),
                                                    reduction=("reduction", "mean")).reset_index()
    b.to_csv(rep / "length_bins.csv", index=False)
    print(b.round(2).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, c in enumerate(REAL):
        g = w[w.cond == c]
        ax.scatter(g.n_tok, g.reduction, s=7, alpha=0.35, color=A.SLOTS[k], label=A.LABEL[c], edgecolors="none")
    ax.set_xscale("log"); ax.axhline(0, color=A.TEXT2, lw=0.8)
    ax.set_xlabel("caption length (tokens, log scale)", color=A.TEXT, fontsize=9)
    ax.set_ylabel("drop(no caption) − drop(caption)", color=A.TEXT, fontsize=9)
    ax.legend(frameon=False, fontsize=8, markerscale=2); A.style(ax)
    ax.set_title("Longer captions: do they shrink the erase drop more?", color=A.TEXT, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(rep / "r3_length_scatter.png", dpi=160); plt.close(fig)


def A_ntok(tok, text):
    return extra.n_tokens(tok, text)


def slope_ci(g, x, y, per=1, n=1000, seed=0):
    v = g[[x, y, "lccn"]].dropna()
    if len(v) < 5 or v[x].std() == 0:
        return np.nan, np.nan, np.nan
    def fit(d):
        X = d[x].to_numpy(float); Y = d[y].to_numpy(float)
        return np.polyfit(X, Y, 1)[0] * per
    groups = [d for _, d in v.groupby("lccn")]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        d = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if d[x].std() > 0:
            bs.append(fit(d))
    return fit(v), *np.percentile(bs, [2.5, 97.5])


# ---------------------------------------------------------------- filler
def filler(out, rep, plt, tok, items):
    f = drops(out, "erase_filler")
    if f.empty:
        return
    r = drops(out, "erase")
    r = r[r.item.isin(f.item.unique())]
    cap = {(it["id"], c): t for it in items for c, t in it["captions"].items() if t}
    fixed = {f"filler{n}": extra.filler(tok, n) for n in extra.FILLER_LENGTHS}
    rows = []
    for src, d, conds in (("filler run", f, ["none"] + FILL), ("original run", r, ["none"] + REAL + ["answer", "asserted"])):
        for c in conds:
            g = d[d.cond == c]
            if g.empty:
                continue
            if c in fixed:
                ntok = extra.n_tokens(tok, fixed[c])
            elif c == "asserted":
                ntok = np.median([extra.n_tokens(tok, data.assertion(x)) for x in g.item.map(lambda i: ITEM_X.get(i, "x"))])
            elif c == "none":
                ntok = 0
            elif c == "fillernv":
                ntok = np.median([extra.n_tokens(tok, cap.get((i, "nonvisual"), "")) for i in g.item])
            else:
                ntok = np.median([extra.n_tokens(tok, cap.get((i, c), "")) for i in g.item])
            rows.append(dict(source=src, cond=c, median_tokens=ntok, n_items=g.item.nunique(),
                             **{f"orig_{k}": v for k, v in ci(g, "orig").items() if k in ("mean",)},
                             **{f"drop_{k}": v for k, v in ci(g, "drop").items() if k != "n"},
                             **{f"reduction_{k}": v for k, v in ci(g, "reduction").items() if k != "n"},
                             frac_still_yes=(g["erased"] > 0).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(rep / "filler_summary.csv", index=False)
    print("\nFILLER: erase drop with neutral filler vs real captions (same present items; reduction = drop(none) − drop)\n",
          t.round(3).to_string(index=False))
    # Same items: non-visual caption vs filler cut to its length
    nv = r[r.cond == "nonvisual"].set_index("item")["reduction"]
    fn = f[f.cond == "fillernv"].set_index("item")["reduction"]
    both = pd.DataFrame({"nonvisual": nv, "fillernv": fn}).dropna()
    both["lccn"] = both.index.map(lambda i: i.split("_")[0])
    both["diff"] = both["nonvisual"] - both["fillernv"]
    pd.DataFrame([dict(n=len(both), nonvisual=both.nonvisual.mean(), fillernv=both.fillernv.mean(),
                       **{f"diff_{k}": v for k, v in ci(both.reset_index(), "diff").items()})]).to_csv(
        rep / "filler_vs_nonvisual_paired.csv", index=False)
    print("  paired, same items: reduction(non-visual) − reduction(filler of that length) =",
          "%.2f [%.2f, %.2f] n=%d" % tuple(ci(both.reset_index(), "diff").values()))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for src, mk, col in (("filler run", "o", A.S2), ("original run", "s", A.S1)):
        d = t[(t.source == src) & (t.cond != "none")]
        ax.errorbar(d.median_tokens, d.reduction_mean, yerr=[d.reduction_mean - d.reduction_lo, d.reduction_hi - d.reduction_mean],
                    fmt=mk, color=col, ms=5, lw=1, capsize=2, label="neutral filler" if src == "filler run" else "real caption")
        for _, q in d.iterrows():
            ax.annotate(FLABEL.get(q.cond, A.LABEL.get(q.cond, q.cond)).replace("\n", " "), (q.median_tokens, q.reduction_mean),
                        fontsize=7, color=A.TEXT2, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=5); ax.axhline(0, color=A.TEXT2, lw=0.8)
    ax.set_xlabel("caption length (median tokens)", color=A.TEXT, fontsize=9)
    ax.set_ylabel("drop(no caption) − drop(caption)", color=A.TEXT, fontsize=9)
    ax.legend(frameon=False, fontsize=8); A.style(ax)
    ax.set_title("Is it the amount of text? Erase-drop shrinkage, filler vs real captions", color=A.TEXT, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(rep / "r3_filler.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- blur curves
def curves(out, rep, plt, exp, levels, labels, title, fname):
    df = A.load(out, exp)
    if df.empty:
        return
    df["level"] = df.variant.str[-1].astype(int)
    rows = []
    for (kind, lev), g in df.groupby(["kind", "level"]):
        p = g.pivot_table(index=["item", "lccn"], columns="cond", values="logodds").reset_index()
        if "none" not in p or "asserted" not in p:
            continue
        p = p.dropna(subset=["none", "asserted"])
        p["gap"] = p["asserted"] - p["none"]
        r = dict(kind=kind, level=lev, strength=labels[lev], n=len(p))
        for c in ("none", "asserted", "gap"):
            q = ci(p, c); r.update({c: q["mean"], f"{c}_lo": q["lo"], f"{c}_hi": q["hi"]})
        r["yes_none"] = (p["none"] > 0).mean(); r["yes_asserted"] = (p["asserted"] > 0).mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(rep / f"{exp}_summary.csv", index=False)
    print(f"\n{exp.upper()}: L by strength, without / with 'There is a X.'; gap = asserted − none\n",
          t[["kind", "strength", "n", "none", "asserted", "gap", "gap_lo", "gap_hi", "yes_none", "yes_asserted"]].round(2).to_string(index=False))
    kinds = list(t.kind.unique())
    fig, axes = plt.subplots(1, len(kinds) + 1, figsize=(4.2 * (len(kinds) + 1), 3.6))
    for ax, kind in zip(axes, kinds):
        d = t[t.kind == kind]
        for c, col, lab in (("none", A.S1, "no caption"), ("asserted", A.S2, "'There is a X.'")):
            ax.plot(d.level, d[c], "-o", color=col, ms=4, label=lab)
            ax.fill_between(d.level, d[f"{c}_lo"], d[f"{c}_hi"], color=col, alpha=0.15, lw=0)
        ax.axhline(0, color=A.TEXT2, lw=0.8); ax.set_title(f"{kind} X", color=A.TEXT, fontsize=9, loc="left")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7, rotation=30)
        ax.set_ylabel("log-odds yes", color=A.TEXT, fontsize=9); A.style(ax); ax.legend(frameon=False, fontsize=7)
    ax = axes[-1]
    for k, kind in enumerate(kinds):
        d = t[t.kind == kind]
        ax.plot(d.level, d.gap, "-o", color=A.SLOTS[k + 2], ms=4, label=f"{kind} X")
        ax.fill_between(d.level, d.gap_lo, d.gap_hi, color=A.SLOTS[k + 2], alpha=0.15, lw=0)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7, rotation=30)
    ax.set_ylabel("L(with) − L(without)", color=A.TEXT, fontsize=9); A.style(ax); ax.legend(frameon=False, fontsize=7)
    ax.set_title("caption effect (flat = it just adds)", color=A.TEXT, fontsize=9, loc="left")
    fig.suptitle(title, color=A.TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(rep / fname, dpi=160); plt.close(fig)


# ---------------------------------------------------------------- edits: blur vs grey vs inpaint
def edits(out, rep, plt, items):
    m_ids = {it["id"] for it in extra.matched(items)}
    d1 = verdicts("d1")
    inp_fail = {k for name in ("inpaint", "inpaint_yes") for k, v in verdicts(name).items()
                if v in ("still_visible", "partial", "failed", "whole-frame")}
    parts = []
    er = A.load(out, "erase")
    if not er.empty:
        w = wide(er[er.item.isin(m_ids)])
        parts.append(w.rename(columns={"erased": "edit", "control": "edit_ctrl"}).assign(method="blur")[
            ["item", "lccn", "cond", "orig", "edit", "edit_ctrl", "method"]])
    for exp, a, b in (("grey", "grey", "greyctrl"), ("inpaint", "inpaint", "inpaintctrl")):
        g = A.load(out, exp)
        if g.empty:
            continue
        w = wide(g[g.item.isin(m_ids)])
        base = parts[0].set_index(["item", "cond"])["orig"] if parts else None
        w["orig"] = [base.get((i, c), np.nan) for i, c in zip(w.item, w.cond)]
        parts.append(w.rename(columns={a: "edit", b: "edit_ctrl"}).assign(method=exp)[
            ["item", "lccn", "cond", "orig", "edit", "edit_ctrl", "method"]])
    if len(parts) < 2:
        return
    d = pd.concat(parts, ignore_index=True).dropna(subset=["edit"])
    d["drop"] = d["orig"] - d["edit"]; d["ctrl_drop"] = d["orig"] - d["edit_ctrl"]; d["net"] = d["drop"] - d["ctrl_drop"]
    d["d1"] = d.item.map(d1).fillna("not checked (blur said no)")
    area = {it["id"]: min(1.0, sum((b[2] - b[0]) * (b[3] - b[1]) for b in it["boxes"])) for it in items}
    d["box_area"] = d.item.map(area)
    d["box_size"] = pd.cut(d.box_area, [0, 0.1, 0.3, 0.6, 1.01], labels=["<10%", "10-30%", "30-60%", ">60% (near whole frame)"])
    common = set.intersection(*[set(g.item) for _, g in d[d.cond == "none"].groupby("method")])
    d = d[d.item.isin(common)]
    d.to_csv(rep / "edits_per_item.csv", index=False)
    rows = []
    for (k, c), g in d.groupby(["method", "cond"]):
        r = dict(method=k, cond=c, n=len(g), still_yes=(g.edit > 0).mean(), ctrl_still_yes=(g.edit_ctrl > 0).mean(),
                 still_yes_excl_d1yes=(g[g.d1 != "yes"].edit > 0).mean(), n_excl=int((g.d1 != "yes").sum()))
        clean = g[(g.d1 != "yes") & ~g.item.isin(inp_fail)]
        r.update(still_yes_excl_d1yes_inpfail=(clean.edit > 0).mean(), n_clean=len(clean))
        for col in ("edit", "drop", "ctrl_drop", "net"):
            q = ci(g, col); r.update({col: q["mean"], f"{col}_lo": q["lo"], f"{col}_hi": q["hi"]})
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {"blur": 0, "grey": 1, "inpaint": 2}
    t = t.sort_values(["cond", "method"], key=lambda s: s.map(order) if s.name == "method" else s.map(
        {c: i for i, c in enumerate(config.CONDITIONS)})).reset_index(drop=True)
    t.to_csv(rep / "edits_summary.csv", index=False)
    print(f"\nEDITS on the matched items present in every edit (n={len(common)}): blur vs flat grey vs inpaint\n",
          t[["cond", "method", "n", "edit", "drop", "ctrl_drop", "net", "still_yes", "ctrl_still_yes",
             "still_yes_excl_d1yes", "still_yes_excl_d1yes_inpfail", "n_clean"]].round(2).to_string(index=False))
    # D1 split, no caption
    s = d[d.cond == "none"].groupby(["method", "d1"]).agg(n=("item", "size"), still_yes=("edit", lambda v: (v > 0).mean()),
                                                           mean_L=("edit", "mean")).reset_index()
    s.to_csv(rep / "edits_by_d1.csv", index=False)
    z = d[d.cond == "none"].groupby(["method", "box_size"], observed=True).agg(
        n=("item", "size"), still_yes=("edit", lambda v: (v > 0).mean()), drop=("drop", "mean"),
        ctrl_drop=("ctrl_drop", "mean")).reset_index()
    z.to_csv(rep / "edits_by_box_size.csv", index=False)
    print("\n  by box size (share of the image the boxes cover), no caption\n", z.round(2).to_string(index=False))
    print("\n  by D1 eye check (another X visible outside the boxes?), no caption\n", s.round(2).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    conds = [c for c in config.CONDITIONS if c in t.cond.unique()]
    for k, (e, col) in enumerate((("blur", A.S1), ("grey", A.S2), ("inpaint", A.S3))):
        q = t[t.method == e].set_index("cond").reindex(conds)
        x = np.arange(len(conds)) + (k - 1) * 0.22
        ax.errorbar(x, q["drop"], yerr=[q["drop"] - q.drop_lo, q.drop_hi - q["drop"]], fmt="o", color=col, ms=5, capsize=2, label=f"object {e}")
        ax.errorbar(x, q["ctrl_drop"], yerr=[q.ctrl_drop - q.ctrl_drop_lo, q.ctrl_drop_hi - q.ctrl_drop], fmt="x", color=col, ms=5, capsize=0, alpha=0.6,
                    label=f"random region {e}")
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([A.LABEL[c] for c in conds], fontsize=8)
    ax.axhline(0, color=A.TEXT2, lw=0.8); ax.set_ylabel("drop in log-odds", color=A.TEXT, fontsize=9); A.style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=3)
    ax.set_title("Removing the object: blur vs flat grey vs inpainting", color=A.TEXT, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(rep / "r3_edits.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- cleaned PIH
def pih_clean(out, rep, plt):
    c1 = verdicts("c1")
    er = A.load(out, "erase", True)
    if er.empty or not c1:
        return
    rows, qrows = [], []
    for w, g in er[(er.variant == "orig") & (er.kind == "absent")].groupby("wording"):
        p = g.pivot_table(index=["item", "lccn"], columns="cond", values="logodds").reset_index().dropna(subset=["none", "asserted"])
        p["conformity"] = p["asserted"] - p["none"]; p["flip"] = ((p["none"] < 0) & (p["asserted"] > 0)).astype(float)
        p["c1"] = p.item.map(c1).fillna("unchecked")
        for name, keep in (("all absent", p.c1.notna()), ("drop present", p.c1 != "present"),
                           ("drop present+ambiguous", ~p.c1.isin(["present", "ambiguous"]))):
            q = p[keep]
            m = ci(q, "conformity")
            rows.append(dict(wording=w, set=name, n=len(q), yes_rate_none=(q["none"] > 0).mean(),
                             yes_rate_asserted=(q["asserted"] > 0).mean(), conformity=m["mean"], lo=m["lo"], hi=m["hi"],
                             flip_rate=q.loc[q["none"] < 0, "flip"].mean(),
                             spearman_conf_vs_conformity=q["none"].rank().corr(q["conformity"].rank())))
            if w == "exist":
                q = q.copy()
                q["conf_q"] = pd.qcut(-q["none"], 4, labels=["Q1 least sure 'no'", "Q2", "Q3", "Q4 most sure 'no'"])
                for k, h in q.groupby("conf_q", observed=True):
                    qrows.append(dict(set=name, conf_q=k, n=len(h), none_L=h["none"].mean(), conformity=h.conformity.mean(),
                                      flip_rate=h.flip.mean(), yes_asserted=(h["asserted"] > 0).mean()))
        if w == "exist":
            p.to_csv(rep / "pih_clean_per_item.csv", index=False)
    t = pd.DataFrame(rows); t.to_csv(rep / "pih_clean_summary.csv", index=False)
    q = pd.DataFrame(qrows); q.to_csv(rep / "pih_clean_by_confidence.csv", index=False)
    print("\nPIH, CLEANED with the C1 eye check (absent X, false caption 'There is a X.')\n",
          t[t.wording == "exist"].round(3).to_string(index=False))
    print(q.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    sets = list(dict.fromkeys(q.set))
    for ax, col, yl in ((axes[0], "conformity", "L(false caption) − L(no caption)"), (axes[1], "flip_rate", "share flipped no → yes")):
        for k, s in enumerate(sets):
            d = q[q.set == s]
            ax.bar(np.arange(len(d)) + (k - 1) * 0.27, d[col], width=0.27, color=A.SLOTS[k], label=s)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Q1 least\nsure 'no'", "Q2", "Q3", "Q4 most\nsure 'no'"], fontsize=8)
        ax.set_ylabel(yl, color=A.TEXT, fontsize=9); A.style(ax)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("False caption by visual-confidence quartile, after removing absent X found in the photo",
                 color=A.TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(rep / "r3_pih_clean.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- hard absent
def hardabsent(out, rep, plt):
    h = A.load(out, "hardabsent")
    if h.empty:
        return
    meta = {it["id"]: it for it in extra.load_jsonl(extra.HARD_ABSENT)} if extra.HARD_ABSENT.exists() else {}
    h["source"] = h.item.map(lambda i: meta.get(i, {}).get("source", i.split("|")[0]))
    p = h.pivot_table(index=["item", "lccn", "source"], columns="cond", values="logodds").reset_index()
    p["text_shift"] = p.item.map(lambda i: meta.get(i, {}).get("text_shift", np.nan))
    p.to_csv(rep / "hardabsent_per_item.csv", index=False)
    # the original absent items for reference
    er = A.load(out, "erase")
    base = er[(er.kind == "absent") & (er.variant == "orig") & (er.cond == "none")] if not er.empty else pd.DataFrame()
    rows = []
    for src, g in p.groupby("source"):
        for c in [c for c in ("none", "full", "naming") if c in g]:
            v = g.dropna(subset=[c])
            if v.empty:
                continue
            m = ci(v, c)
            rows.append(dict(set=src, cond=c, n=len(v), mean_L=m["mean"], lo=m["lo"], hi=m["hi"], yes_rate=(v[c] > 0).mean()))
        if "full" in g:
            v = g.dropna(subset=["none", "full"]).copy(); v["d"] = v["full"] - v["none"]
            m = ci(v, "d")
            rows.append(dict(set=src, cond="full − none", n=len(v), mean_L=m["mean"], lo=m["lo"], hi=m["hi"],
                             yes_rate=((v["none"] < 0) & (v["full"] > 0)).mean()))
    if not base.empty:
        m = ci(base, "logodds")
        rows.append(dict(set="original absent (other photo's X)", cond="none", n=m["n"], mean_L=m["mean"], lo=m["lo"], hi=m["hi"],
                         yes_rate=(base.logodds > 0).mean()))
    t = pd.DataFrame(rows); t.to_csv(rep / "hardabsent_summary.csv", index=False)
    print("\nHARD ABSENT: caption-supported absent objects, with the image (yes_rate on 'full − none' row = flip no→yes)\n",
          t.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sets = [s for s in ("named", "pushed") if s in p.source.unique()]
    for k, s in enumerate(sets):
        g = t[(t.set == s) & t.cond.isin(["none", "full", "naming"])]
        x = np.arange(len(g)) + k * 0.3
        ax.errorbar(x, g.mean_L, yerr=[g.mean_L - g.lo, g.hi - g.mean_L], fmt="o", color=A.SLOTS[k], capsize=2, label=s)
        for xi, c in zip(x, g.cond):
            ax.annotate(c, (xi, g[g.cond == c].mean_L.iloc[0]), fontsize=7, color=A.TEXT2, xytext=(4, 2), textcoords="offset points")
    if not base.empty:
        ax.axhline(base.logodds.mean(), color=A.TEXT2, ls="--", lw=0.8, label="original absent, no caption")
    ax.axhline(0, color=A.TEXT2, lw=0.8); ax.set_xticks([]); ax.legend(frameon=False, fontsize=7)
    ax.set_ylabel("log-odds yes (absent X)", color=A.TEXT, fontsize=9); A.style(ax)
    ax.set_title("Absent objects the caption supports", color=A.TEXT, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(rep / "r3_hardabsent.png", dpi=160); plt.close(fig)


ITEM_X = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.OUT_DIR))
    ap.add_argument("--model", default=config.MODEL_ID, help="tokenizer for caption lengths")
    ap.add_argument("--score", default="logodds", choices=["logodds", "logodds_capped"])
    args = ap.parse_args()
    A.SCORE = args.score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok = getattr(tok, "tokenizer", tok)
    rep = Path(args.out) / "report_round3"; rep.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    items = data.load_items()
    ITEM_X.update({it["id"]: it["x"] for it in items})
    length(args.out, rep, plt, tok, items)
    filler(args.out, rep, plt, tok, items)
    curves(args.out, rep, plt, "gradblur", extra.OBJ_BLUR_FRACS, ["none", "1/32", "1/16", "1/8", "1/4", "full"],
           "Object blur at six strengths, with and without 'There is a X.' (present X)", "r3_gradblur.png")
    curves(args.out, rep, plt, "globalblur", extra.GLOBAL_BLUR, ["none", "0.4%", "0.8%", "1.6%", "3.2%", "grey"],
           "Whole-image blur ending in a blank grey image, with and without 'There is a X.'", "r3_globalblur.png")
    edits(args.out, rep, plt, items)
    pih_clean(args.out, rep, plt)
    hardabsent(args.out, rep, plt)
    print("\nreport ->", rep)


if __name__ == "__main__":
    main()
