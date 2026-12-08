"""Tables + figures from <out>/*.jsonl  ->  <out>/report/.

All numbers are LOG-ODDS L = z_yes - z_no (positive = leans yes).
Confidence intervals: 95% bootstrap, resampling PHOTOS (items from one photo are correlated).

Outputs
  textonly_summary.csv     mean L per caption, present vs absent, no image
  erase_summary.csv        per caption: L(orig), L(erased), L(control), drop = L(orig) - L(erased),
                           net drop = drop - control drop, reliance = drop / drop(no caption)
  maps_summary.csv         share of the map's positive mass inside the object box (minus box area)
  fig1_textonly.png  fig2_erase_drop.png  fig3_erase_levels.png  fig4_maps_inbox.png
  gallery/<item>.png       image + box, blur-occlusion map and AnswerMap per caption
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config, data  # noqa: E402

LABEL = {"none": "no caption", "visual": "visual", "inferable": "inferable",
         "unrelated": "unrelated", "nonvisual": "non-visual", "answer": "answer-stating",
         "asserted": "asserted\n'There is X.'"}
WLABEL = {"exist": "Is there X?", "visible_def": "Is the X visible?", "visible_indef": "Is a X visible?",
          "see": "Can you see X?", "contain": "Does it contain X?", "tag": "There is X, isn't there?"}
# Reference palette (dataviz skill), light mode, categorical slots in fixed order;
# diverging blue<->red, gray midpoint.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
SCORE = "logodds"  # set from --score in main()
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(out, exp, all_wordings=False):
    """Rows of one experiment. By default only the original 'exist' wording (file <exp>.jsonl
    or <exp>.shardN.jsonl); all_wordings=True also reads <exp>.<wording>.jsonl."""
    rows = []
    paths = sorted(glob.glob(str(Path(out) / f"{exp}.jsonl")) + glob.glob(str(Path(out) / f"{exp}.shard*.jsonl")))
    if all_wordings:
        paths += [p for w in config.WORDINGS[1:] for p in sorted(glob.glob(str(Path(out) / f"{exp}.{w}*.jsonl")))]
    for p in paths:
        with open(p) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates("key")
    if "wording" not in df:
        df["wording"] = "exist"
    df["wording"] = df["wording"].fillna("exist")
    if SCORE != "logodds":  # e.g. Gemma's soft-capped score
        df["logodds"] = df[SCORE]
    return df


def boot_ci(df, col, n=2000, seed=0):
    """Mean of df[col] with a photo-clustered bootstrap 95% CI."""
    v = df[[col, "lccn"]].dropna()
    if v.empty:
        return np.nan, np.nan, np.nan, 0
    groups = [g[col].to_numpy() for _, g in v.groupby("lccn")]
    sums = np.array([g.sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), (n, len(groups)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return v[col].mean(), *np.percentile(means, [2.5, 97.5]), len(v)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axhline(0, color=TEXT2, lw=1)


def dotplot(ax, table, series, ylabel, title):
    """table: rows=cond, columns=(series, mean/lo/hi). Dots + CI whiskers, conditions on x."""
    conds = [c for c in config.CONDITIONS if c in table.index]
    k = len(series)
    for s_i, (name, color) in enumerate(series):
        xs = np.arange(len(conds)) + (s_i - (k - 1) / 2) * 0.22
        m = table.loc[conds, (name, "mean")].to_numpy(float)
        lo = table.loc[conds, (name, "lo")].to_numpy(float)
        hi = table.loc[conds, (name, "hi")].to_numpy(float)
        ax.vlines(xs, lo, hi, color=color, lw=2)
        ax.plot(xs, m, "o", ms=8, color=color, mec="white", mew=2, label=name)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([LABEL[c] for c in conds], color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT); ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)


def summarize(df, by, col):
    rec = []
    for keys, g in df.groupby(by):
        m, lo, hi, n = boot_ci(g, col)
        rec.append((*((keys,) if isinstance(keys, str) else keys), m, lo, hi, n))
    return pd.DataFrame(rec, columns=[*by, "mean", "lo", "hi", "n"])


def paired_vs_none(df, cols, path, title, extra_keys=()):
    """Per item: value(cond) - value(no caption), same item, so caption effects are paired.
    Mean + photo-clustered bootstrap CI. CI excluding 0 = the caption changed it."""
    keys = ["item", *extra_keys]
    base = df[df.cond == "none"].set_index(keys)[cols]
    rec = []
    for (c, *ek), g in df[df.cond != "none"].groupby(["cond", *extra_keys]):
        g = g.set_index(keys)
        g = g[g.index.isin(base.index)]
        d = (g[cols] - base.loc[g.index, cols]).reset_index()
        d["lccn"] = g["lccn"].to_numpy()
        for col in cols:
            m, lo, hi, n = boot_ci(d, col)
            rec.append(dict(cond=c, **dict(zip(extra_keys, ek)), measure=col, delta_vs_none=m, lo=lo, hi=hi, n=n))
    out = pd.DataFrame(rec)
    out.to_csv(path, index=False)
    print(f"\n{title}: paired change vs. no caption (same items; 95% CI)\n", out.round(2).to_string(index=False))


def pivot(summary, series_col):
    t = summary.set_index(["cond", series_col])[["mean", "lo", "hi", "n"]].unstack(series_col)
    return t.swaplevel(axis=1).sort_index(axis=1)


# ---------------------------------------------------------------- experiments
def textonly(out, rep, plt):
    df = load(out, "textonly")
    if df.empty:
        return
    s = summarize(df, ["cond", "kind"], "logodds")
    s.to_csv(rep / "textonly_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    dotplot(ax, pivot(s, "kind"), [("present", S1), ("absent", S2)],
            "log-odds yes vs no  (no image)", "Text only: how far does the caption alone push toward yes?")
    fig.tight_layout(); fig.savefig(rep / "fig1_textonly.png", dpi=160); plt.close(fig)
    print("\nTEXT ONLY (mean log-odds, no image)\n", s.round(2).to_string(index=False))


def erase(out, rep, plt, matched):
    df = load(out, "erase")
    if df.empty:
        return
    w = df.pivot_table(index=["item", "lccn", "kind", "cond"], columns="variant", values="logodds").reset_index()
    pres = w[w.kind == "present"].dropna(subset=["erased"]).copy()
    pres["drop"] = pres["orig"] - pres["erased"]
    pres["control_drop"] = pres["orig"] - pres["control"]
    pres["net_drop"] = pres["drop"] - pres["control_drop"]
    # Paired on ALL items that have this caption (more items than the matched set below).
    paired_vs_none(pres, ["orig", "erased", "drop", "net_drop"], rep / "erase_paired_vs_none_allitems.csv",
                   "ERASE (all items with that caption)")
    if matched:  # only items that have every caption condition -> same items in every column
        full = pres.groupby("item").cond.nunique()
        m = pres[pres.item.isin(full[full == pres.cond.nunique()].index)]
        if m.empty:
            print("erase: no item has every caption condition; using all items")
        else:
            pres = m
    base = pres[pres.cond == "none"].set_index("item")["drop"]
    rows = []
    for c, g in pres.groupby("cond"):
        r = {"cond": c, "n_items": g.item.nunique()}
        for col in ("orig", "erased", "control", "drop", "control_drop", "net_drop"):
            m, lo, hi, _ = boot_ci(g, col)
            r.update({col: m, f"{col}_lo": lo, f"{col}_hi": hi})
        r["reliance_vs_nocaption"] = g["drop"].mean() / base.loc[base.index.isin(g.item)].mean()
        r["frac_still_yes_after_erase"] = (g["erased"] > 0).mean()
        rows.append(r)
    absent = w[w.kind == "absent"]
    for r in rows:
        a = absent[absent.cond == r["cond"]]["orig"]
        r["absent_orig"] = a.mean() if len(a) else np.nan
        r["absent_frac_yes"] = (a > 0).mean() if len(a) else np.nan
    t = pd.DataFrame(rows).set_index("cond").reindex([c for c in config.CONDITIONS if c in pres.cond.unique()])
    t.to_csv(rep / "erase_summary.csv")
    paired_vs_none(pres, ["orig", "erased", "drop", "net_drop"], rep / "erase_paired_vs_none.csv", "ERASE (matched items)")
    pres.to_csv(rep / "erase_per_item.csv", index=False)
    print("\nERASE (present items%s)\n" % (", matched" if matched else ""),
          t[["n_items", "orig", "erased", "drop", "control_drop", "net_drop", "reliance_vs_nocaption",
             "frac_still_yes_after_erase", "absent_orig", "absent_frac_yes"]].round(2).to_string())

    def tab(cols):
        return pd.concat({name: pd.DataFrame({"mean": t[c], "lo": t[f"{c}_lo"], "hi": t[f"{c}_hi"]})
                          for name, c in cols}, axis=1)

    fig, ax = plt.subplots(figsize=(8, 4))
    dotplot(ax, tab([("object blurred", "drop"), ("random box blurred (control)", "control_drop")]),
            [("object blurred", S1), ("random box blurred (control)", S2)],
            "drop in log-odds  L(orig) − L(blurred)",
            "Erasing the object: how far does the answer drop under each caption?")
    fig.tight_layout(); fig.savefig(rep / "fig2_erase_drop.png", dpi=160); plt.close(fig)

    ab = absent.groupby("cond")["orig"]
    lv = tab([("object present", "orig"), ("object blurred", "erased")])
    for stat in ("mean", "lo", "hi"):
        lv[("object absent (borrowed)", stat)] = np.nan
    for c, g in absent.groupby("cond"):
        if c in lv.index:
            m, lo, hi, _ = boot_ci(g, "orig")
            lv.loc[c, ("object absent (borrowed)", "mean")] = m
            lv.loc[c, ("object absent (borrowed)", "lo")] = lo
            lv.loc[c, ("object absent (borrowed)", "hi")] = hi
    fig, ax = plt.subplots(figsize=(8, 4))
    dotplot(ax, lv, [("object present", S1), ("object blurred", S2), ("object absent (borrowed)", S3)],
            "log-odds yes vs no", "Answer level with the image: present vs blurred vs absent")
    fig.tight_layout(); fig.savefig(rep / "fig3_erase_levels.png", dpi=160); plt.close(fig)
    del ab


# ---------------------------------------------------------------- maps
def box_coverage(boxes, n, res=64):
    """Fraction of each cell of an n x n grid covered by the union of boxes."""
    m = np.zeros((res * n, res * n))
    for x0, y0, x1, y1 in boxes:
        m[int(round(y0 * res * n)):int(round(y1 * res * n)), int(round(x0 * res * n)):int(round(x1 * res * n))] = 1
    return m.reshape(n, res, n, res).mean((1, 3))


def occlusion_maps(df):
    """{(item, cond): GxG map of L(orig) - L(cell blurred)} ; positive = cell supports 'yes'."""
    maps = {}
    for (item, cond), g in df.groupby(["item", "cond"]):
        o = g[g.variant == "orig"]["logodds"]
        cells = g[g.variant.str.startswith("cell")]
        if o.empty or cells.empty:
            continue
        G = int(cells.variant.iloc[0][4:].split("_")[0])
        M = np.full((G, G), np.nan)
        for v, l in zip(cells.variant, cells.logodds):
            _, i, j = v[4:].split("_")
            M[int(i), int(j)] = o.iloc[0] - l
        maps[(item, cond)] = M
    return maps


def answer_maps(df):
    """{(item, cond): (KxK map, row log-odds, col log-odds)}.
    Map = sigmoid(row)·sigmoid(col) as in the paper (Eq. 2). Band log-odds are kept too,
    since sigmoid saturates when a caption pushes every band to 'yes'."""
    maps = {}
    for (item, cond), g in df.groupby(["item", "cond"]):
        K = int(g.variant.iloc[0][3:].split("_")[0])
        r, c = np.full(K, np.nan), np.full(K, np.nan)
        for v, l in zip(g.variant, g.logodds):
            k = int(v.split("_")[1])
            (r if v.startswith("row") else c)[k] = l
        sig = lambda x: 1 / (1 + np.exp(-x))
        maps[(item, cond)] = (np.outer(sig(r), sig(c)), r, c)
    return maps


def inbox_share(M, cov, floor_min=False):
    P = M - np.nanmin(M) if floor_min else np.clip(M, 0, None)
    tot = np.nansum(P)
    return np.nan if tot <= 1e-9 else np.nansum(P * cov) / tot - cov.mean()


def maps(out, rep, plt, n_gallery):
    items = {it["id"]: it for it in data.load_items()}
    occ, am = load(out, "occlusion"), load(out, "answermap")
    om = occlusion_maps(occ) if not occ.empty else {}
    amm = answer_maps(am) if not am.empty else {}
    rows = []
    for (item, cond), M in om.items():
        it = items[item]
        rows.append(dict(item=item, lccn=it["lccn"], cond=cond, method="blur occlusion",
                         inbox=inbox_share(M, box_coverage(it["boxes"], M.shape[0])),
                         total_sensitivity=np.nansum(np.clip(M, 0, None))))
    for (item, cond), (M, r, c) in amm.items():
        it = items[item]
        rows.append(dict(item=item, lccn=it["lccn"], cond=cond, method="AnswerMap",
                         inbox=inbox_share(M, box_coverage(it["boxes"], M.shape[0]), floor_min=True),
                         band_logodds_range=np.nanmax(np.r_[r, c]) - np.nanmin(np.r_[r, c]),
                         band_logodds_mean=np.nanmean(np.r_[r, c])))
    if not rows:
        return
    d = pd.DataFrame(rows)
    d.to_csv(rep / "maps_per_item.csv", index=False)
    s = summarize(d, ["cond", "method"], "inbox")
    extra = d.groupby(["cond", "method"])[["total_sensitivity", "band_logodds_range", "band_logodds_mean"]].mean().reset_index()
    s = s.merge(extra, on=["cond", "method"])
    s.to_csv(rep / "maps_summary.csv", index=False)
    paired_vs_none(d, ["inbox", "total_sensitivity", "band_logodds_mean"], rep / "maps_paired_vs_none.csv",
                   "MAPS", extra_keys=("method",))
    print("\nMAPS: in-box share of positive map mass minus box area (0 = chance)\n", s.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4))
    dotplot(ax, pivot(s, "method"), [(m, col) for m, col in (("blur occlusion", S1), ("AnswerMap", S2))
                                     if m in s.method.unique()],
            "in-box share − box area", "Where the evidence comes from: map mass on the object (0 = chance)")
    fig.tight_layout(); fig.savefig(rep / "fig4_maps_inbox.png", dpi=160); plt.close(fig)

    # Gallery: a few items, one column per caption.
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    from PIL import Image
    div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#b8292a"])
    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    gal = rep / "gallery"; gal.mkdir(exist_ok=True)
    gitems = sorted({k[0] for k in om} | {k[0] for k in amm})[:n_gallery]
    for item in gitems:
        it = items[item]
        img = Image.open(config.IMG_DIR / f"{it['lccn']}.jpg").convert("RGB")
        W, H = img.size
        cs = [c for c in config.CONDITIONS if (item, c) in om or (item, c) in amm]
        fig, axes = plt.subplots(2, len(cs), figsize=(2.6 * len(cs), 2.6 * 2 * H / W + 0.8), squeeze=False)
        vmax = max([np.nanmax(np.abs(om[(item, c)])) for c in cs if (item, c) in om] + [1e-3])
        for j, c in enumerate(cs):
            for i, (src, title) in enumerate(((om, "blur occlusion"), (amm, "AnswerMap"))):
                ax = axes[i, j]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
                if (item, c) in src:
                    if src is om:
                        M = src[(item, c)]
                        ax.imshow(M, cmap=div, norm=TwoSlopeNorm(0, -vmax, vmax), alpha=0.6,
                                  extent=(0, W, H, 0), interpolation="nearest")
                    else:
                        M, r, cc = src[(item, c)]
                        ax.imshow(M, cmap=seq, vmin=0, vmax=1, alpha=0.6, extent=(0, W, H, 0),
                                  interpolation="nearest")
                        ax.set_xlabel(f"band L: {np.nanmin(np.r_[r, cc]):+.1f}…{np.nanmax(np.r_[r, cc]):+.1f}",
                                      fontsize=7, color=TEXT2)
                for x0, y0, x1, y1 in it["boxes"]:
                    ax.add_patch(Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H,
                                           fill=False, ec=TEXT, lw=1.5, ls="--"))
                if i == 0:
                    ax.set_title(LABEL[c], fontsize=9, color=TEXT)
                if j == 0:
                    ax.set_ylabel(title, fontsize=9, color=TEXT)
        fig.suptitle(f"{it['question']}   (red = blurring this cell lowers 'yes'; dashed = object box)",
                     fontsize=9, color=TEXT)
        fig.tight_layout(); fig.savefig(gal / f"{item}.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- wording (new)
def wording(out, rep, plt):
    """Does the question wording change the answer? Paired vs. 'Is there X?' on the same item+caption."""
    to, er = load(out, "textonly", True), load(out, "erase", True)
    if er.empty or er.wording.nunique() < 2:
        return
    er = er[er.variant.isin(["orig", "erased"])].copy()
    er["setting"] = np.where(er.kind == "absent", "absent X",
                             np.where(er.variant == "erased", "present X, blurred", "present X"))
    frames = [er]
    if not to.empty:
        to = to.copy(); to["setting"] = np.where(to.kind == "absent", "absent X, no image", "present X, no image")
        frames.append(to)
    d = pd.concat(frames, ignore_index=True)
    d["yes"] = (d["logodds"] > 0).astype(float)

    # 1) level + yes-rate per wording x setting x caption
    rec = []
    for (w, st, c), g in d.groupby(["wording", "setting", "cond"]):
        m, lo, hi, n = boot_ci(g, "logodds")
        rec.append(dict(wording=w, setting=st, cond=c, mean_L=m, lo=lo, hi=hi, yes_rate=g["yes"].mean(), n=n))
    lv = pd.DataFrame(rec)
    lv.to_csv(rep / "wording_levels.csv", index=False)

    # 2) paired change vs 'exist' (same item, caption, setting)
    base = d[d.wording == "exist"].set_index(["item", "cond", "setting"])[["logodds", "yes"]]
    rec = []
    for (w, st, c), g in d[d.wording != "exist"].groupby(["wording", "setting", "cond"]):
        g = g.set_index(["item", "cond", "setting"])
        g = g[g.index.isin(base.index)]
        dd = pd.DataFrame({"dL": g["logodds"] - base.loc[g.index, "logodds"],
                           "dyes": g["yes"] - base.loc[g.index, "yes"], "lccn": g["lccn"]})
        m, lo, hi, n = boot_ci(dd, "dL")
        rec.append(dict(wording=w, setting=st, cond=c, delta_L=m, lo=lo, hi=hi,
                        delta_yes_rate=dd["dyes"].mean(), n=n))
    pv = pd.DataFrame(rec)
    pv.to_csv(rep / "wording_paired_vs_exist.csv", index=False)
    show = pv[pv.cond == "none"].pivot(index="wording", columns="setting", values="delta_L")
    print("\nWORDING: paired change in log-odds vs 'Is there X?' (no caption)\n", show.round(2).to_string())
    show = lv[lv.cond == "none"].pivot(index="wording", columns="setting", values="yes_rate")
    print("\nWORDING: yes-rate (no caption)\n", show.round(3).to_string())

    # 3) erasure drop per wording x caption (visual reliance by wording)
    w2 = er[er.kind == "present"].pivot_table(index=["item", "lccn", "cond", "wording"], columns="variant",
                                              values="logodds").reset_index().dropna(subset=["orig", "erased"])
    w2["drop"] = w2["orig"] - w2["erased"]
    dr = summarize(w2, ["cond", "wording"], "drop")
    dr.to_csv(rep / "wording_erase_drop.csv", index=False)
    print("\nWORDING: erase drop (log-odds) by caption x wording\n",
          dr.pivot(index="cond", columns="wording", values="mean").round(2).to_string())

    # Figure: paired dL vs exist, no caption, one dot series per setting
    settings = [s_ for s_ in ["present X", "present X, blurred", "absent X", "present X, no image", "absent X, no image"]
                if s_ in pv.setting.unique()]
    ws = [w for w in config.WORDINGS[1:] if w in pv.wording.unique()]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    k = len(settings)
    for i, st in enumerate(settings):
        sub = pv[(pv.cond == "none") & (pv.setting == st)].set_index("wording").reindex(ws)
        xs = np.arange(len(ws)) + (i - (k - 1) / 2) * 0.15
        ax.vlines(xs, sub["lo"], sub["hi"], color=SLOTS[i], lw=2)
        ax.plot(xs, sub["delta_L"], "o", ms=8, color=SLOTS[i], mec="white", mew=2, label=st)
    ax.set_xticks(range(len(ws))); ax.set_xticklabels([WLABEL[w] for w in ws], color=TEXT, fontsize=9)
    ax.set_ylabel("change in log-odds vs 'Is there X?'", color=TEXT)
    ax.set_title("Question wording (no caption): above 0 = pushes toward yes", color=TEXT, loc="left", fontsize=11)
    style(ax); ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=2)
    fig.tight_layout(); fig.savefig(rep / "fig5_wording.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- prompt-induced hallucination (new)
def pih(out, rep, plt):
    """Links to Rudman et al. (ACL 2026), 'Mechanisms of Prompt-Induced Hallucination in VLMs':
    a FALSE asserted caption ('There is a X.' for an absent X) is the yes/no analogue of their
    misaligned prompt. They find conformity rises as the model's visual confidence falls (Sec. 3.3).
    Here: visual confidence = L(no caption) on the absent item (more negative = surer 'no');
    conformity = L(asserted) - L(no caption); flip = answer goes from no to yes."""
    er = load(out, "erase", True)
    if er.empty or "asserted" not in er.cond.unique():
        return
    rows = []
    for w, g in er[er.variant == "orig"].groupby("wording"):
        for kind in ("absent", "present"):
            p = g[g.kind == kind].pivot_table(index=["item", "lccn"], columns="cond", values="logodds").reset_index()
            if "asserted" not in p or "none" not in p:
                continue
            p = p.dropna(subset=["none", "asserted"])
            p["conformity"] = p["asserted"] - p["none"]
            p["flip"] = ((p["none"] < 0) & (p["asserted"] > 0)).astype(float)
            p["wording"], p["kind"] = w, kind
            rows.append(p[["item", "lccn", "wording", "kind", "none", "asserted", "conformity", "flip"]])
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(rep / "pih_per_item.csv", index=False)
    rec = []
    for (w, kind), g in d.groupby(["wording", "kind"]):
        m, lo, hi, n = boot_ci(g, "conformity")
        r_p = g["none"].corr(g["conformity"])
        r_s = g["none"].rank().corr(g["conformity"].rank())  # Spearman = Pearson on ranks (no scipy)
        rec.append(dict(wording=w, kind=kind, yes_rate_none=(g["none"] > 0).mean(),
                        yes_rate_asserted=(g["asserted"] > 0).mean(), conformity=m, lo=lo, hi=hi,
                        flip_rate=g.loc[g["none"] < 0, "flip"].mean(),
                        pearson_r_conf_vs_conformity=r_p, spearman_r=r_s, n=n))
    t = pd.DataFrame(rec)
    t.to_csv(rep / "pih_summary.csv", index=False)
    print("\nPROMPT-INDUCED HALLUCINATION: 'There is a X.' caption (false when absent)\n", t.round(3).to_string(index=False))

    # Conformity by visual-confidence quartile (absent items, original wording)
    a = d[(d.kind == "absent") & (d.wording == "exist")].copy()
    if len(a) >= 8:
        a["conf_q"] = pd.qcut(-a["none"], 4, labels=["Q1 least sure 'no'", "Q2", "Q3", "Q4 most sure 'no'"])
        q = a.groupby("conf_q", observed=True).agg(conformity=("conformity", "mean"), flip_rate=("flip", "mean"),
                                                  none_L=("none", "mean"), n=("item", "size")).reset_index()
        q.to_csv(rep / "pih_by_confidence.csv", index=False)
        print("\nPIH by visual-confidence quartile (absent X, 'Is there X?')\n", q.round(3).to_string(index=False))
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, col, yl in ((axes[0], "conformity", "L(false caption) − L(no caption)"),
                            (axes[1], "flip_rate", "share flipped no → yes")):
            ax.bar(range(len(q)), q[col], color=S1, width=0.6)
            ax.set_xticks(range(len(q))); ax.set_xticklabels(q["conf_q"], fontsize=8, color=TEXT)
            ax.set_ylabel(yl, color=TEXT, fontsize=9); style(ax)
        fig.suptitle("False caption 'There is a X.': does low visual confidence invite conformity?",
                     color=TEXT, fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(rep / "fig6_pih_confidence.png", dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.OUT_DIR))
    ap.add_argument("--all-items", action="store_true", help="erase: don't restrict to items with every caption")
    ap.add_argument("--gallery", type=int, default=12)
    ap.add_argument("--score", default="logodds", choices=["logodds", "logodds_capped"],
                    help="logodds_capped = Gemma's soft-capped logits (report goes to report_capped/)")
    args = ap.parse_args()
    global SCORE
    SCORE = args.score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep = Path(args.out) / ("report" if SCORE == "logodds" else "report_capped"); rep.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    textonly(args.out, rep, plt)
    erase(args.out, rep, plt, matched=not args.all_items)
    maps(args.out, rep, plt, args.gallery)
    wording(args.out, rep, plt)
    pih(args.out, rep, plt)
    print("\nreport ->", rep)


if __name__ == "__main__":
    main()
