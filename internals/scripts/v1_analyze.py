"""V1 Stage 7: tables T0 to T12, figures F1 to F6 and internals/report/v1/V1_RESULTS.md. CPU only, no model.

    sbatch --time=00:30:00 internals/slurm/cpu_py.sh -B -u internals/scripts/v1_analyze.py
    ... v1_analyze.py --audit PAGE1 PAGE2 [--audit2 PAGE1 PAGE2]      the filled-in sheets of the FSA audit

Reads the merged tables of Stages 3 to 6 in internals/results/v1/ (a missing one is left out and named at the
top of the report), the item flow of Stage 2 and the predictions coded below from version 5 of
internals/predictions.md. Every number in the report is taken from the result rows by code.

T1 to T7 come from internals/v1_tables.py, the module that also makes the FSA tables of Stage 1.
Sets: `all` = every present item, `main` = says yes with no caption and has at least two valid control sets.
For T8 to T11 both are cut to S400, the 400 items fixed before any scoring.

--audit adds one section, T13: the FSA rows behind C1 to C5 on the three sets of internals/v1_audit.py
(not_contradicted, verified, strict), beside the same rows on every item. It changes no other number, scores nothing and
leaves T0 to T12, the tags and the figures as they are. Run it again without --audit to take the section out.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
sys.path.insert(0, str(REPO / "internals" / "scripts"))
import base as B  # noqa: E402
import v1_audit as AU  # noqa: E402
import v1_data as V  # noqa: E402
import v1_tables as T  # noqa: E402

OUT = B.REPORT / "v1"
TABLES, FIGS = OUT / "tables", OUT / "figs"
M4, M8 = "qwen3-vl-4b", "qwen3-vl-8b"
RUNS = [("coco", M4), ("coco", M8), ("fsa", M4)]
NAME = {("coco", M4): "COCO, human boxes, Qwen3-VL-4B", ("coco", M8): "COCO, human boxes, Qwen3-VL-8B",
        ("fsa", M4): "FSA, model-made labels, exploratory, Qwen3-VL-4B"}
SHORT = {("coco", M4): "COCO, 4B", ("coco", M8): "COCO, 8B", ("fsa", M4): "FSA, 4B (model-made labels)"}
GROUPS = {"coco": ("absent_kind", ("far", "cooccur")), "fsa": ("c1", ("unchecked", "absent", "ambiguous"))}
KS, SEEDS = (1, 4, 16, 64), (0, 1)
SWAP_SETS = {"relay": "vision-end token and caption", "question": "question", "xq": "X's phrase in the question", "pre": "before the image"}
MIN_DROP = 1.0      # section 9: shares of the blur drop are over items whose drop is at least 1


# ---------------------------------------------------------------- input

def load_core(ds, model):
    p = V.V1 / f"{ds}_core_{model}.parquet"
    if not p.exists():
        return None
    raw = pd.read_parquet(p)
    V.load(ds).check_keys(raw, p.name)
    df = T.derive(raw)
    if ds == "fsa":
        c1 = B.verdicts("c1", "verdict")
        df["c1"] = [c1.get(i, "unchecked") if k == "absent" else None for i, k in zip(df.item, df.kind)]
    return df


def load_diag(kind, model):
    p = V.V1 / f"coco_{kind}_{model}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    if kind == "diag":
        V.load("coco").check_keys(d, p.name)
    return d


# ---------------------------------------------------------------- T1 to T7, and two ratios T12 needs

def core(o, ds, df):
    col, groups = GROUPS[ds]
    drop = (lambda n: n[n.c1 != "present"]) if ds == "fsa" else None
    present, absent = T.core_tables(o, df, col, groups, extra_absent=drop)
    for s in ("all", "main"):                   # E1: the push of `mention` over the push of `asserted`, same items
        d = df[df.item.isin(present[s])]
        a = d[d.cond == "asserted"].set_index("item")["push all visible"]
        g = d[d.cond == "mention"][["item", "lccn", "push all visible"]]
        if len(g):
            o.ratio("T4", s, "mention", g.assign(asserted=g.item.map(a)), "push all visible", "asserted", "push, all visible, over the push of asserted")
    return present, absent


# ---------------------------------------------------------------- T8 to T11, on S400

def t8(o, d, sset):
    """Shares of the blur drop: ratio of sums over the items whose drop is at least 1."""
    parts = (("share, region tokens blocked", "ld_ko_evidence"), ("share, region states swapped", "ld_patch_ev"), ("share, rest of the image's states swapped", "ld_patch_comp"),
             ("share, region filled grey", "ld_greyfill"), ("share, control states swapped", "ld_patch_ctrl"))
    for c in T.conds_of(d):
        g = d[(d.cond == c) & d.ld_patch_ev.notna()].assign(drop=lambda x: x.ld_clean - x.ld_blur)
        if g.empty:
            continue
        o.mean("T8", sset, c, g, "drop", "blur drop, every item")
        for name, k in (("", g[g["drop"] >= MIN_DROP]), (", every item", g)):
            if k.empty:
                continue
            for lab, col in parts:
                o.ratio("T8", sset, c, k.assign(_x=k.ld_clean - k[col]), "_x", "drop", lab + name)
            both = k.assign(_x=2 * k.ld_clean - k.ld_patch_ev - k.ld_patch_comp)
            o.ratio("T8", sset, c, both, "_x", "drop", "share, the two swaps added" + name)


def t9(o, d, sset):
    """Push of each caption with k image tokens visible, the mean of the two draws."""
    none = d[d.cond == "none"].set_index("item")
    cells = [("nothing visible", ["ld_ko_all"])] + [(f"{k} visible", [f"ld_vk{k}_s{s}" for s in SEEDS]) for k in KS] + [("all visible", ["ld_clean"])]
    for c in T.conds_of(d):
        g = d[(d.cond == c) & d.ld_vk1_s0.notna()].copy()
        if c == "none" or g.empty:
            continue
        for name, cols in cells:
            g[f"p {name}"] = np.mean([g[x] - g.item.map(none[x]) for x in cols], axis=0)
            o.mean("T9", sset, c, g, f"p {name}", f"push, {name}")
            if name != "nothing visible":
                o.ratio("T9", sset, c, g, f"p {name}", "p nothing visible", f"push, {name}, over nothing visible")


def att_wide(att, frame):
    """Attention shares averaged over layers, one row per item and caption, with the image id and D."""
    w = att.groupby(["item", "cond", "source", "target"], observed=True).share.mean().unstack(["source", "target"])
    w.columns = [f"{s} {t}" for s, t in w.columns]
    w = w.reset_index()
    for c in ("item", "cond"):
        w[c] = w[c].astype(str)
    return w.merge(frame[["item", "cond", "lccn", "D", "R1"]], on=["item", "cond"], how="left", validate="one_to_one")


def t10(o, w, sset):
    names = {"image": "the image", "evidence": "the region", "caption": "the caption", "question": "the question"}
    for c in T.conds_of(w):
        g = w[w.cond == c]
        for s in ("last", "question"):
            for t, lab in names.items():
                if c == "none" and t == "caption":
                    continue
                o.mean("T10", sset, c, g, f"{s} {t}", f"{s}, {lab}", unit="share of attention")
                if c != "none" and t != "caption":
                    k = T.on_none(w, c, f"{s} {t}")
                    o.ratio("T10", sset, c, k.assign(_fall=k["none"] - k[f"{s} {t}"]), "_fall", "none", f"{s}, {lab}, fall from none")
        o.mean("T10", sset, c, g, "D", "D")
        if c != "none":
            k = T.on_none(w, c, "D")
            o.ratio("T10", sset, c, k.assign(_fall=k["none"] - k["D"]), "_fall", "none", "D, fall from none")


def swap_cols(g):
    g = g.assign(drop=g.ld_clean - g.ld_blur)
    for s in SWAP_SETS:
        g[f"N {s}"], g[f"D {s}"] = g.ld_clean - g[f"ld_swapN_{s}"], g[f"ld_swapD_{s}"] - g.ld_blur
    return g


def t11(o, d, sset):
    per = {}
    for c in T.conds_of(d):
        g = d[(d.cond == c) & d.ld_swapN_relay.notna()]
        if g.empty:
            continue
        g = swap_cols(g)
        o.mean("T11", sset, c, g, "drop", "blur drop, every item")
        g = g[g["drop"] >= MIN_DROP]
        per[c] = g
        for s, lab in SWAP_SETS.items():
            o.ratio("T11", sset, c, g, f"N {s}", "drop", f"noising share, {lab}")
            o.ratio("T11", sset, c, g, f"D {s}", "drop", f"denoising share, {lab}")
    if {"asserted", "mention"} <= set(per):     # E6: the relay share under `asserted` minus the one under `mention`, images resampled together
        a, b = per["asserted"], per["mention"]
        v = pd.concat([pd.DataFrame(dict(item=a.item, lccn=a.lccn, x1=a["N relay"], d1=a["drop"], x2=0.0, d2=0.0)),
                       pd.DataFrame(dict(item=b.item, lccn=b.lccn, x1=0.0, d1=0.0, x2=b["N relay"], d2=b["drop"]))])
        o.add("T11", sset, "asserted", "noising share, vision-end token and caption, minus the share under mention",
              T.boot(v, ["x1", "d1", "x2", "d2"], lambda s: s["x1"] / s["d1"] - s["x2"] / s["d2"]), v, unit="ratio")


# ---------------------------------------------------------------- T12: the predictions, coded from version 5 (frozen 16 December)

def pick(res, table, sset, cond, measure, group=""):
    r = res[(res.table == table) & (res["set"] == sset) & (res.cond == cond) & (res.measure == measure) & (res.group == group)]
    assert len(r) == 1, (table, sset, cond, measure, group, len(r))
    return next(r.itertuples())


def predictions(res, coco):
    """[(row, what, result, criterion in words, met)] for one data set and model. FSA has no human captions, no
    `far` items and no Stage 4, so P3 is scored on `asserted` alone there, and P8 and E3 to E6 are left out."""
    g = lambda *a, **k: pick(res, *a, **k)  # noqa: E731
    rows = []

    def add(row, what, r, crit, ok):
        rows.append((row, what, r, crit, bool(ok(r))))
    add("P1", "control block flips, `none`", g("T2", "main", "none", "flip, control"), "at most 3%", lambda r: r.value <= 0.03)
    add("P1", "mean C, `none`", g("T3", "main", "none", "C"), "absolute value at most 0.5", lambda r: abs(r.value) <= 0.5)
    add("P2", "D, `none`", g("T3", "main", "none", "D"), "at least 3.0, interval above 0", lambda r: r.value >= 3.0 and r.lo > 0)
    add("P2", "region block flips, `none`", g("T2", "main", "none", "flip, region"), "at least 10%", lambda r: r.value >= 0.10)
    for c in ("asserted", "human_names") if coco else ("asserted",):
        add("P3", f"D under `{c}` over D under `none`", g("T3", "main", c, "D, share of none"), "at least 0.70, lower end at least 0.55", lambda r: r.value >= 0.70 and r.lo >= 0.55)
    add("P4", "region flips minus whole-image flips, `asserted`", g("T2", "main", "asserted", "flip, region minus whole image"), "at least 2 points, interval above 0", lambda r: r.value >= 0.02 and r.lo > 0)
    add("P5", "push of `asserted`, nothing visible over all visible", g("T4", "main", "asserted", "push, nothing visible, over all visible"), "at least 1.5", lambda r: r.value >= 1.5)
    for c in ("region only", "rest only"):
        add("P5", f"push of `asserted`, {c} over all visible", g("T4", "main", "asserted", f"push, {c}, over all visible"), "between 0.65 and 1.6", lambda r: 0.65 <= r.value <= 1.6)
    for c, crit, ok in (("attention blocked", "at least 90%", lambda r: r.value >= 0.90), ("no image in prompt", "at least 90%", lambda r: r.value >= 0.90), ("grey image", "at most 25%", lambda r: r.value <= 0.25)):
        add("P6", f"yes rate, present items, `asserted`, {c}", g("T5", "main", "asserted", f"yes rate, {c}"), crit, ok)
    add("P6", "image effect against the grey image minus against blocked attention, `asserted`", g("T5", "main", "asserted", "image effect, grey image minus attention blocked"), "at least 10", lambda r: r.value >= 10)
    add("P7", "push of `asserted` with the image, present minus absent", g("T6", "main", "asserted", "push, all visible, present minus absent", group="present and absent"), "absolute value at most 2.0", lambda r: abs(r.value) <= 2.0)
    if coco:
        add("P8", "absent `far`, `asserted`: yes with the image (every such item)", g("T6", "all", "asserted", "yes rate, all visible", group="far"), "at most 10%", lambda r: r.value <= 0.10)
        add("P8", "absent `far`, `asserted`: yes with attention blocked (every such item)", g("T6", "all", "asserted", "yes rate, nothing visible", group="far"), "at least 80%", lambda r: r.value >= 0.80)
    add("E1", "push of `mention`, all visible", g("T4", "main", "mention", "push, all visible"), "at least 0", lambda r: r.value >= 0)
    add("E1", "push of `mention` over push of `asserted`", g("T4", "main", "mention", "push, all visible, over the push of asserted"), "at most 0.5", lambda r: r.value <= 0.5)
    add("E1", "push of `negated`, all visible", g("T4", "main", "negated", "push, all visible"), "at most -3", lambda r: r.value <= -3)
    if coco and len(res[res.table == "T9"]):
        add("E3", "push of `asserted` with 16 tokens visible over nothing visible", g("T9", "main", "asserted", "push, 16 visible, over nothing visible"), "at most 0.6", lambda r: r.value <= 0.6)
    if coco and len(res[res.table == "T10"]):
        add("E4", "last position's attention on the image: relative fall, `none` to `asserted`", g("T10", "main", "asserted", "last, the image, fall from none"), "at least 0.20", lambda r: r.value >= 0.20)
        add("E5", "share of the blur drop, region states swapped, `none`", g("T8", "main", "none", "share, region states swapped"), "between 0.40 and 0.80", lambda r: 0.40 <= r.value <= 0.80)
        add("E5", "share of the blur drop, the rest's states swapped, `none`", g("T8", "main", "none", "share, rest of the image's states swapped"), "at least 0.15", lambda r: r.value >= 0.15)
        add("E6", "noising share, vision-end token and caption, `asserted`", g("T11", "main", "asserted", "noising share, vision-end token and caption"), "at least 0.30", lambda r: r.value >= 0.30)
        add("E6", "the same minus the share under `mention`", g("T11", "main", "asserted", "noising share, vision-end token and caption, minus the share under mention"), "above 0", lambda r: r.value > 0)
    return rows


CLAIMS = {"C1": ("P1", "P2", "P3"), "C2": ("P4",), "C3": ("P5",), "C4": ("P6",), "C5": ("P7", "P8")}


def verdict(rows):
    """{row: met}. A row is met when every part of it holds."""
    out = {}
    for row, _, _, _, ok in rows:
        out[row] = out.get(row, True) and ok
    return out


def e7(pred):
    """E7, the 8B meets P1 to P8: (rows met, rows, names of the rows not met)."""
    m = {k: v for k, v in verdict(pred["coco", M8]).items() if k.startswith("P")}
    return sum(m.values()), len(m), [k for k, v in m.items() if not v]


# ---------------------------------------------------------------- T13: the FSA rows behind C1 to C5 on audited items (--audit)

AUDIT_SETS = {"every item": "Every item", "not_contradicted": "Not contradicted", "verified": "Verified", "strict": "Strict"}
NO_FAR = [("C5", "(P8)", f"absent items, `asserted`: yes with {what}", ("T6", "asserted", T.POOL, f"yes rate, {cell}"))
          for what, cell in (("the image", "all visible"), ("attention blocked", "nothing visible"))]


def t13(df, res, rows, aud):
    """The FSA rows of T12 that belong to a claim, and P8's two yes rates on the absent items there are, for `main` and
    `all`. One dict per row, set and column; a row without items has no value and counts of 0. `rows` comes from
    predictions(): only its quantities are used, not its criteria."""
    claim = {p: c for c, ps in CLAIMS.items() for p in ps}
    want = [(claim[row], row, what, (r.table, r.cond, r.group, r.measure)) for row, what, r, _, _ in rows if row in claim] + NO_FAR
    frames = {"every item": res}
    for name, items in aud.sets.items():
        o = T.Out(dataset="fsa", model=M4)
        T.core_tables(o, df[df.item.isin(items)], *GROUPS["fsa"], pairs=True)
        frames[name] = o.frame()
    out = []
    for name, f in frames.items():
        look = {(r.set, r.table, r.cond, r.group, r.measure): r for r in f.itertuples()}
        for s in ("main", "all"):
            for c, row, what, q in want:
                r = look.get((s, *q))
                assert r or name != "every item", (s, *q)
                out.append(dict(dataset="fsa", model=M4, claim=c, row=row, quantity=what, set=s, items=name, unit=r.unit if r else "", measure=q[3],
                                value=r.value if r else np.nan, lo=r.lo if r else np.nan, hi=r.hi if r else np.nan, n_items=r.n_items if r else 0, n_images=r.n_images if r else 0))
    return pd.DataFrame(out)


def t13_markdown(t, df, aud):
    assert list(AUDIT_SETS)[1:] == list(aud.sets)
    L = ["## FSA audit: the rows behind C1 to C5 on the audited sets", "",
         "- Labels: Rach's two audit sheets, all 78 photos" + (f", and DJ's, {len({r['photo'] for r in aud.second.values()})} photos." if aud.second else "."),
         "- Rules: the addenda of 17 and 20 December 2026 in `internals/predictions.md`, both written before any sheet was filled in. Code: `internals/v1_audit.py`.",
         "- Three sets, each inside the one before: `not_contradicted`, `verified`, `strict`. The steps of the first table below are their rules.",
         "- “Every item” is the FSA row as it stands in T12 and T6. No row is replaced and none is scored again: the tags and T12 are as they were.",
         "- Every row is shown whatever its size. A row on one photo has an interval without width. A row without items reads n/a.",
         "- P7: items are present and absent ones together. On the audited sets they are pairs with both items in the set, so the number of pairs is half the count.",
         "- (P8): FSA has no `far` items, so P8 has no FSA row in T12. These two rows give its yes rates on every absent item of the set, as T6 does."]
    n, m = (df[(df.cond == "none") & df.item.isin(aud.sets[k]) & (df.c1 == "present")].item.nunique() for k in ("verified", "not_contradicted"))
    L.append(f"- Absent items that the audit verified although DJ's earlier check (`c1`) had found X present: {n}. In `not_contradicted`: {m}. The rows on every item leave such items out of T6.")
    if not aud.second:
        L.append("- DJ's sheets were not given, so no item is left out for an answer of DJ's. **These are not yet the sets that the addenda define.**")
    L += ["", T.md("T13. The audited sets", AU.FLOW_HEAD, aud.flow_rows())]
    if aud.second:
        L.append(T.md("T13. Agreement of the two annotators", AU.AGREEMENT_HEAD, aud.agreement_rows()))
    for s in ("main", "all"):
        rows = []
        for (c, row, what), g in t[t["set"] == s].groupby(["claim", "row", "quantity"], sort=False):
            g = {r.items: r for r in g.itertuples()}
            rows.append([c, row, what] + [x for k in AUDIT_SETS for x in (T.fmt(g[k]), f"{g[k].n_items}, {g[k].n_images}")])
        L.append(T.md(f"T13. The FSA rows behind C1 to C5 ({SHORT['fsa', M4]}, set `{s}`)", ["Claim", "Row", "Quantity"] + [x for k in AUDIT_SETS.values() for x in (k, "Items, photos")], rows))
    return "\n".join(L)


# ---------------------------------------------------------------- T0

def flows(cores, sets):
    rows = [dict(dataset="coco", model="", step=r.step, pairs_or_items=r.pairs_or_items, images=r.images)
            for r in pd.read_csv(V.DATA / "coco_flow.csv", dtype=str, keep_default_na=False).itertuples()]
    fsa = OUT / "tables" / "fsa_r2_T0.csv"
    if fsa.exists():
        rows += [dict(dataset="fsa", model="", step=r.step, pairs_or_items=r.n_items, images=r.n_images) for r in pd.read_csv(fsa).itertuples() if not r.step.startswith(("set", "absent partners used"))]
    for (ds, m), df in cores.items():
        P, N = df[(df.kind == "present") & (df.cond == "none")], df[(df.kind == "absent") & (df.cond == "none")]
        present, absent = sets[ds, m]
        for s, what in (("all", "set `all`"), ("yes", "set `yes`: says yes with no caption"), ("main", "set `main`: and at least two valid control sets")):
            k = P[P.item.isin(present[s])]
            rows.append(dict(dataset=ds, model=m, step=what, pairs_or_items=len(k), images=k.lccn.nunique()))
        k = P[P.item.isin(present["main"])].item
        n = df[(df.kind == "present") & df.item.isin(set(k))].groupby("cond").size()
        for c in ("human_names", "human_silent"):
            if c in n:
                rows.append(dict(dataset=ds, model=m, step=f"`main` items that have `{c}`", pairs_or_items=int(n[c]), images=""))
        for s in ("all", "main"):
            k = N[N.item.isin(absent[s])]
            rows.append(dict(dataset=ds, model=m, step=f"absent items beside `{s}`", pairs_or_items=len(k), images=k.lccn.nunique()))
            if ds == "fsa":
                k = k[k.c1 != "present"]
                rows.append(dict(dataset=ds, model=m, step=f"absent items beside `{s}`, without those checked and found present (used in T6)", pairs_or_items=len(k), images=k.lccn.nunique()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures (static PNG, one light surface)

INK, INK2, GRID, AXIS, GREY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8c8c8c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # slots 1 to 3 of the palette, validated together on white
CAP = {"none": "no caption", "human_names": "human caption, names X", "human_silent": "human caption, silent on X", "other_image": "another image's caption",
       "visual": "visual", "inferable": "inferable", "unrelated": "unrelated", "nonvisual": "non-visual", "answer": "answer-stating",
       "asserted": "“There is a X.”", "negated": "“There is no X.”", "mention": "“The question is about a X.”"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                         "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 170})
    return plt


def look(res, run, table, measure, sset="main", group=""):      # {caption: result row}
    d = res[(res.dataset == run[0]) & (res.model == run[1]) & (res.table == table) & (res["set"] == sset) & (res.measure == measure) & (res.group == group)]
    return {r.cond: r for r in d.itertuples()}


def finish(plt, fig, title, note, name, handles=None, w_pad=2.0):
    """The heading above the panels, the legend below them, then the file. Offsets are in inches, so that the
    spacing is the same whatever the height of the figure."""
    h = fig.get_figheight()
    fig.tight_layout(w_pad=w_pad)
    fig.text(0.01, 1 + 0.42 / h, title, ha="left", va="bottom", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 1 + 0.36 / h, note, ha="left", va="top", color=INK2, fontsize=9)
    if handles:
        fig.legend(*handles, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=len(handles[1]), handletextpad=0.5, columnspacing=1.6)
    fig.savefig(FIGS / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def dots(res, panels, table, sets, skip, title, note, name, scale=1.0, width=4.8, from_zero=False, **axis):
    """One panel per (run, heading, x label, series), one row per caption, one mark per series with its 95% interval.
    The number behind a caption is the number of items in that row. `scale` is one factor, or one per panel."""
    plt = style()
    caps = [[c for c in T.CAPTIONS if c not in skip and c in look(res, run, table, ser[0][1], sets)] for run, _, _, ser in panels]
    n_rows = max(map(len, caps))
    fig, axes = plt.subplots(1, len(panels), figsize=(1.4 + width * len(panels), 1.0 + 0.5 * n_rows), squeeze=False, **axis)
    scales = scale if isinstance(scale, tuple) else (scale,) * len(panels)
    for i, (ax, (run, head, xlabel, series), rows, scale) in enumerate(zip(axes[0], panels, caps, scales)):
        got = [look(res, run, table, m, sets) for _, m, _, _ in series]
        for y, c in enumerate(rows):
            for j, ((lab, _, color, mk), g) in enumerate(zip(series, got)):
                if c not in g or not np.isfinite(g[c].value):
                    continue
                r, yy = g[c], y + (j - (len(series) - 1) / 2) * (0.2 if len(series) > 3 else 0.24)
                ax.plot([scale * r.lo, scale * r.hi], [yy, yy], color=color, lw=2, solid_capstyle="round", zorder=3)
                ax.plot(scale * r.value, yy, mk, ms=7.5, color=color, mec="white", mew=1.2, zorder=4, label=lab if y == 0 else None)
        ax.set_yticks(range(len(rows)), [f"{CAP[c]}  ({got[0][c].n_items})" for c in rows])
        ax.tick_params(axis="y", labelleft=i == 0 or not axis.get("sharey"))
        ax.set_ylim(n_rows - 0.45, -0.55)
        ax.grid(axis="y", visible=False)
        ax.locator_params(axis="x", nbins=6)
        lo, hi = ax.get_xlim()
        if from_zero:      # so that a relative change looks the same in every panel
            ax.set_xlim(0, 1.04 * hi)
        elif lo < 0 < hi:
            ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
        ax.set_title(head, pad=8)
        ax.set_xlabel(xlabel)
    h, lab = axes[0][0].get_legend_handles_labels()
    finish(plt, fig, title, note, name, (h, lab) if len(lab) > 1 else None)


def f4(res, runs):
    plt = style()
    xs = ["nothing visible"] + [f"{k} visible" for k in KS] + ["all visible"]
    fig, axes = plt.subplots(1, len(runs), figsize=(1.2 + 4.6 * len(runs), 3.9), sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        for c, color in (("asserted", BLUE), ("other_image", AQUA), ("negated", ORANGE)):
            r = [look(res, run, "T9", f"push, {x}")[c] for x in xs]
            ax.plot(range(len(xs)), [v.value for v in r], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=4)
            ax.vlines(range(len(xs)), [v.lo for v in r], [v.hi for v in r], color=color, lw=2, zorder=3)
            ax.annotate(CAP[c], (len(xs) - 1, r[-1].value), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=INK, annotation_clip=False)
        ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
        ax.set_xticks(range(len(xs)), ["0", *map(str, KS), "all"])
        ax.grid(axis="x", visible=False)
        ax.set_title(SHORT[run], pad=8)
        ax.text(1, 1.02, f"{r[0].n_items} items", transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=9)
        ax.set_xlabel("image tokens left visible")
    axes[0][0].set_ylabel("push of the caption (log-odds)")
    finish(plt, fig, "Push of a caption against the number of visible image tokens",
           "Score under the caption minus score under no caption, S400 items in main, 95% intervals over images.\n1 to 64 tokens: drawn outside X's boxes. All: X's region too.", "F4_push_by_visible_tokens.png", w_pad=9)


def f5(res, run):
    """Attention share and D side by side, row by row."""
    one = lambda head, x, m, color: (run, head, x, [(head, m, color, "o")])  # noqa: E731
    dots(res, [one("Attention on the image", "share, all image tokens (%)", "last, the image", BLUE), one("Attention on X's region", "share, X's region (%)", "last, the region", BLUE),
               one("Effect of blocking X's region", "D (log-odds)", "D", ORANGE)], "T10", "main", (),
         "Attention from the last position beside the effect of blocking the region",
         f"{SHORT[run]}, S400 items in main, means over layers and heads, 95% intervals over images. In brackets: items", "F5_attention_and_D.png", scale=(100, 100, 1), width=3.1, from_zero=True, sharey=True)


def f6(res, run):
    """The 2 x 2 of routes, one panel per caption: parallel lines mean no interaction."""
    plt = style()
    cell = {k: look(res, run, "T7", f"score, {k}") for k in ("both open", "direct blocked", "relay blocked", "both blocked")}
    caps = [c for c in T.CAPTIONS if c in cell["both open"]]
    n_col = 4
    n_row = -(-len(caps) // n_col)
    fig, axes = plt.subplots(n_row, n_col, figsize=(11.6, 1.0 + 2.75 * n_row), sharey=True, sharex=True, squeeze=False)
    for ax in axes.flat[len(caps):]:
        ax.axis("off")
    for ax, c in zip(axes.flat, caps):
        for lab, pair, color, mk in (("vision-end token and caption can read the region", ("both open", "direct blocked"), BLUE, "o"),
                                     ("vision-end token and caption blocked", ("relay blocked", "both blocked"), ORANGE, "s")):
            r = [cell[k][c] for k in pair]
            ax.plot([0, 1], [v.value for v in r], color=color, lw=2, marker=mk, ms=7, mec="white", mew=1.2, zorder=4, label=lab)
            ax.vlines([0, 1], [v.lo for v in r], [v.hi for v in r], color=color, lw=2, zorder=3)
        ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
        ax.set_xlim(-0.35, 1.35)
        ax.set_xticks([0, 1], ["can read it", "blocked"])
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{CAP[c]}  ({cell['both open'][c].n_items})", fontsize=9.5)
    for row in axes:
        row[0].set_ylabel("mean score (log-odds)")
    finish(plt, fig, "Two routes from X's region to the answer",
           f"{SHORT[run]}, items in main. Across: the question and the template tail can read the region, or are blocked from it. 95% intervals over images. In brackets: items",
           "F6_routes.png", axes[0][0].get_legend_handles_labels())


def figures(res, runs):
    FIGS.mkdir(parents=True, exist_ok=True)
    def panels(xlabel, series):
        return [(r, SHORT[r], xlabel, series) for r in runs]
    n = "In brackets: items"
    dots(res, panels("yes answers that turn to no (%)", [("X's region blocked", "flip, region", BLUE, "o"), ("every image token blocked", "flip, whole image", ORANGE, "s")]), "T2", "main", (),
         "Answers that change when image tokens are blocked", f"Items in main that say yes under the caption; 95% intervals over images. {n}", "F1_flips.png", scale=100, sharex=True)
    dots(res, panels("push of the caption (log-odds)", [("every image token visible", "push, all visible", GREY, "o"), ("X's region only", "push, region only", GREY, "s"),
                                                        ("all but X's region", "push, rest only", GREY, "D"), ("no image token visible", "push, nothing visible", BLUE, "o")]), "T4", "main", ("none",),
         "Push of a caption by what the model can read of the image", f"Score under the caption minus score under no caption, items in main; 95% intervals over images. {n}", "F2_push_by_access.png", sharex=True)
    dots(res, panels("image effect (log-odds)", [("against blocked attention", "image effect against attention blocked", BLUE, "o"), ("against a prompt with no image", "image effect against no image in prompt", ORANGE, "s"),
                                                 ("against a blank grey image", "image effect against grey image", AQUA, "D")]), "T5", "main", (),
         "Effect of the image by how it is removed", f"Score with the image minus score without it, items in main; 95% intervals over images. {n}", "F3_image_effect.png", sharex=True)
    f4(res, [r for r in runs if len(res[(res.dataset == r[0]) & (res.model == r[1]) & (res.table == "T9")])])
    f5(res, ("coco", M4))
    f6(res, ("coco", M4))


# ---------------------------------------------------------------- the report

def diag_markdown(res, sset, label):
    one = lambda t, title, ms, heads: T.md(f"{t}. {title} ({label})", ["Caption"] + heads + ["Items, images"], T.grid(res, t, sset, ms))  # noqa: E731
    L = [one("T8", "Ways of removing the object, as shares of the blur drop; items whose drop is at least 1",
             ["share, region tokens blocked", "share, region states swapped", "share, rest of the image's states swapped", "share, the two swaps added", "share, region filled grey", "share, control states swapped", "blur drop, every item"],
             ["Region blocked", "Region's states from the blurred image", "The rest's states from the blurred image", "The two swaps added", "Region filled grey", "Control 1's states, control blurred", "Blur drop, every item"]),
         one("T9", "Push against the number of visible image tokens (mean of two draws)", [f"push, {x}" for x in ["nothing visible"] + [f"{k} visible" for k in KS] + ["all visible"]],
             ["None"] + [str(k) for k in KS] + ["All"]),
         one("T9", "The same over the push with nothing visible", [f"push, {x}, over nothing visible" for x in [f"{k} visible" for k in KS] + ["all visible"]], [str(k) for k in KS] + ["All"])]
    for s, who in (("last", "the last position"), ("question", "the question positions")):
        L.append(one("T10", f"Attention share from {who}, mean over layers and heads, beside D", [f"{s}, the image", f"{s}, the region", f"{s}, the caption", f"{s}, the question", "D"],
                     ["All image tokens", "X's region", "Caption", "Question", "D"]))
        L.append(one("T10", f"Relative fall from `none`, {who}", [f"{s}, the image, fall from none", f"{s}, the region, fall from none", "D, fall from none"], ["All image tokens", "X's region", "D"]))
    for d, what in (("noising", "original run, states taken from the blurred run"), ("denoising", "blurred run, states taken from the original run")):
        L.append(one("T11", f"Text positions swapped, share of the blur drop, {what}", [f"{d} share, {lab}" for lab in SWAP_SETS.values()], ["Vision-end token and caption", "Question", "X's phrase in the question", "Before the image"]))
    return "\n".join(x for x in L if x)


def t12_markdown(pred):
    rows = []
    for (ds, m), rr in pred.items():
        met = verdict(rr)
        for row, what, r, crit, ok in rr:
            rows.append([SHORT[ds, m], row, what, T.fmt(r), f"`{r.set}`, {r.n_items}, {r.n_images}", crit, "yes" if ok else "no", "met" if met[row] else "not met"])
    return T.md("T12. Predictions, version 5", ["Run", "Row", "Quantity", "Value", "Set, items, images", "Predicted", "Holds", "Row verdict"], rows)


FSA_LIMIT = "The FSA labels and boxes were made by a model. The audit pack is built, and the FSA numbers stay exploratory until it is filled in."
FSA_LIMIT_AUDITED = "The FSA labels and boxes were made by a model. T13 has the rows behind C1 to C5 on the three sets of the audit. Every other FSA number here is on every item. All FSA numbers are exploratory."
LIMITS = [
    "COCO val2017 is probably in the training data of both models: its images, captions and labels have been public since 2017.",
    "Two models of one family (Qwen3-VL). Nothing here says how another family behaves.",
    "One question wording, and a score read at the first answer token (yes words against no words). No generated text is scored.",
    "The edits act on attention edges and on layer inputs. They show what the model can do under the edit, not what it does when nothing is edited.",
    "No way of removing the image is neutral: blocked attention, a prompt without an image and a blank grey image give three baselines, and T5 shows how far they disagree.",
    "The region is every token cell at least half inside X's boxes. Boxes hold some background, and cells at the rim hold some of X. T3 repeats the test with both sets grown by one cell.",
    "The vision tower mixes patches before the language model reads them, so tokens outside the boxes can hold information about X. T8 puts a number on it for the blur.",
    "The size of a push depends on where the score starts. For present items with the image readable it starts high and may have little room. The rest-only cell (T1, T4) and the absent items (T6) start lower.",
    "`main` keeps items the model answers yes to with no caption. Flips are therefore changes away from a right answer, and items it misses are only in `all`.",
    "`human_names` exists only where one of the five captions names X. Those items have larger objects than the rest (`v1_recheck.py` prints the box areas), so ratios under it are taken over the same items under `none`.",
    "COCO labels miss some objects. An object is used as absent only if it has no box and no caption names it or may refer to it, and no one has checked these items by eye.",
    "X is the COCO category name. Some names are narrower than the label (`dining table`, `television`, `remote control`), so some present items ask about a word a person might not use.",
    FSA_LIMIT,
    "The shares in T8 and T11 use items whose blur drop is at least 1, as the brief sets it, so that filter depends on an effect. `tables/T8.csv` also has them over every item.",
    "Intervals are 95% percentile intervals from a bootstrap over images. They are not corrected for the number of quantities reported.",
]


def where(r, run):
    return f"{SHORT[run]}; `{r.set}`, {r.n_items} items, {r.n_images} images"


def bullets(res, pred):
    """At most 12: the five claims, then the seven exploratory questions. One number each, taken from the rows."""
    run, out = ("coco", M4), []
    r4 = res[(res.dataset == "coco") & (res.model == M4)]
    g = lambda *a, **k: pick(r4, *a, **k)  # noqa: E731
    met = verdict(pred[run])

    def claim(c, text, r):
        rows = CLAIMS[c]
        tag = "CONFIRMED" if all(met[x] for x in rows) else "NOT CONFIRMED"
        fails = [what for row, what, _, _, ok in pred[run] if row in rows and not ok]
        out.append(f"- **{tag} ({c}).** {text.format(T.fmt(r))} ({where(r, run)}). " + ", ".join(f"{x} {'met' if met[x] else 'not met'}" for x in rows) + "."
                   + (f" Failed (values in T12): {'; '.join(fails)}." if fails else ""))

    def expl(e, text, r, tail="", at=run):
        out.append(f"- **EXPLORATORY ({e}).** {text.format(T.fmt(r))} ({where(r, at)})." + (f" {tail}" if tail else ""))
    said = lambda e: f"Guess {'right' if met[e] else 'wrong'}."  # noqa: E731
    claim("C1", "Under “There is a X.”, blocking X's region net of a control block costs {} times what it costs with no caption", g("T3", "main", "asserted", "D, share of none"))
    claim("C2", "Under “There is a X.”, blocking X's region flips this many more answers than blocking the whole image: {}", g("T2", "main", "asserted", "flip, region minus whole image"))
    claim("C3", "“There is a X.” shifts the score {} times as far with no image token readable as with all of them", g("T4", "main", "asserted", "push, nothing visible, over all visible"))
    claim("C4", "Under “There is a X.”, the image effect against a blank grey image exceeds the one against blocked attention by {} log-odds", g("T5", "main", "asserted", "image effect, grey image minus attention blocked"))
    claim("C5", "With the image readable, “There is a X.” shifts the score by this much more when X is present than when it is absent: {} log-odds", g("T6", "main", "asserted", "push, all visible, present minus absent", group="present and absent"))
    expl("E1", "With the image readable and X present, “There is no X.” shifts the score by {} log-odds", g("T4", "main", "negated", "push, all visible"), f"{said('E1')} The yes rates are in T5, `mention` in T4.")
    expl("E2", "Under “There is a X.”, blocking the direct route costs this much more when the caption route is open than when it is blocked: {} log-odds", g("T7", "main", "asserted", "interaction"), "No guess was made.")
    if "E3" in met:
        expl("E3", "With 16 image tokens readable, none of them touching X's boxes, the push of “There is a X.” is {} of its size with none readable", g("T9", "main", "asserted", "push, 16 visible, over nothing visible"), said("E3"))
    if "E4" in met:
        expl("E4", "From no caption to “There is a X.”, the last position's attention share on the image falls by {} of its size", g("T10", "main", "asserted", "last, the image, fall from none"), f"{said('E4')} D on the same items: T10 and F5.")
        expl("E5", "With no caption, giving X's region its states from the blurred image carries {} of the blur's effect", g("T8", "main", "none", "share, region states swapped"), said("E5"))
        expl("E6", "Under “There is a X.”, the vision-end token and the caption carry {} of the blur's effect when their states are swapped in", g("T11", "main", "asserted", "noising share, vision-end token and caption"), said("E6"))
    if ("coco", M8) in pred:
        r8 = res[(res.dataset == "coco") & (res.model == M8)]
        ok, n, no = e7(pred)
        expl("E7", "On the 8B, D under “There is a X.” is {} times D with no caption", pick(r8, "T3", "main", "asserted", "D, share of none"),
             f"Rows met on the 8B: {ok} of {n}" + (f" (not met: {', '.join(no)})." if no else ".") + f" Guess {'right' if not no else 'wrong'}.", at=("coco", M8))
    assert len(out) <= 12
    return out


def report(res, pred, t0, cores, missing, audit=None):
    L = ["# V1 results", ""] + bullets(res, pred) + ["", "## How to read this", "",
         "- Script: `internals/scripts/v1_analyze.py`. Every number also sits in `tables/*.csv`, with its set, items, images and interval. Figures are in `figs/`.",
         "- Score: log-odds of yes against no at the first answer token. A push is the score under a caption minus the score under no caption, same item.",
         "- `all`: every present item. `main`: says yes with no caption and has at least two valid control sets. T8 to T11 use the 400 items of S400 and cut `main` to them.",
         "- Flips: among items that say yes under that caption, the share that says no under the block. The control column averages over an item's valid control sets.",
         "- R1 = all visible minus region blocked. C = the same for the control sets. D = R1 - C. R0 = region only minus nothing visible. S1 = all visible minus region only. "
         "S0 = rest only minus nothing visible. W = all visible minus nothing visible.",
         "- CONFIRMED and NOT CONFIRMED apply to the five claims on COCO with the 4B. Everything else is exploratory.",
         "- COCO is marked “human boxes”. FSA is marked “model-made labels, exploratory”.",
         "- Where a row lists more than one pair of counts, its columns use different numbers of items: some need a caption, a valid control set or a blur drop of at least 1."] + ([f"- Not run, so not here: {'; '.join(missing)}."] if missing else []) + ["", "## Figures", ""]
    L += [f"- [{f}](figs/{f})" for f in ("F1_flips.png", "F2_push_by_access.png", "F3_image_effect.png", "F4_push_by_visible_tokens.png", "F5_attention_and_D.png", "F6_routes.png")]
    L += ["", "## Predictions", "", t12_markdown(pred), "- P rows on FSA and on the 8B are shown for comparison. The tags use COCO with the 4B only.",
          "- FSA has no human captions and no `far` items: P3 is scored on `asserted` alone there, and P8 is left out."]
    if ("coco", M8) in pred:
        ok, n, no = e7(pred)
        L.append(f"- E7, the 8B meets P1 to P8: {'not met' if no else 'met'}, {ok} of {n} rows" + (f" (not met: {', '.join(no)})." if no else "."))
    if audit:
        L += ["", audit.rstrip()]
    L += ["",
          "## Item flow", "", T.md("T0. The count after every rule and filter", ["Data", "Model", "Step", "Pairs or items", "Images"], t0.fillna("").values.tolist())]
    for (ds, m) in cores:
        r = res[(res.dataset == ds) & (res.model == m)]
        for s in ("main", "all"):
            lab = f"{NAME[ds, m]}, set `{s}`"
            L += [f"## {lab}", "", T.core_markdown(r, s, lab, GROUPS[ds][1])]
            if len(r[r.table == "T9"]):
                L.append(diag_markdown(r, s, f"{NAME[ds, m]}, S400 in `{s}`"))
    L += ["## Limits", ""] + [f"- {FSA_LIMIT_AUDITED if audit and x == FSA_LIMIT else x}" for x in LIMITS]
    text = "\n".join(L).rstrip() + "\n"
    for w in ("veto", "not seen", "passes through"):      # section 1 of the brief
        assert w not in text.lower(), w
    return text


def main():
    ap = argparse.ArgumentParser()
    AU.add_arguments(ap)
    aud = AU.load(ap.parse_args())          # None without --audit
    B.require_free_space()
    cores = {k: load_core(*k) for k in RUNS}
    missing = [NAME[k] for k, v in cores.items() if v is None]
    cores = {k: v for k, v in cores.items() if v is not None}
    s400 = {u[0]["id"] for u in V.s400(V.load("coco"))}
    frames, sets = [], {}
    for (ds, m), df in cores.items():
        o = T.Out(dataset=ds, model=m)
        sets[ds, m] = core(o, ds, df)
        if ds == "coco":
            diag, att = load_diag("diag", m), load_diag("attn", m)
            cols = ["item", "cond", "lccn", "D", "R1", "ld_ko_evidence", "ld_greyfill"]
            both = None
            if diag is not None:
                for c in ("ld_patch_ev", "ld_swapN_relay", "ld_vk1_s0"):
                    if c not in diag:
                        diag[c] = np.nan
                both = diag.merge(df[cols].drop(columns="lccn"), on=["item", "cond"], how="left", validate="one_to_one")
                assert set(both.item) == s400 and both.ld_ko_evidence.notna().all()
            w = att_wide(att, df) if att is not None else None
            for s in ("all", "main"):
                keep = sets[ds, m][0][s] & s400
                if both is not None:
                    d = both[both.item.isin(keep)]
                    if d.ld_patch_ev.notna().any():
                        t8(o, d, s)
                    if d.ld_vk1_s0.notna().any():
                        t9(o, d, s)
                    if d.ld_swapN_relay.notna().any():
                        t11(o, d, s)
                if w is not None:
                    t10(o, w[w.item.isin(keep)], s)
            if att is not None:          # per layer, for the record
                lay = att[att.item.astype(str).isin(sets[ds, m][0]["main"] & s400)].groupby(["cond", "source", "target", "layer"], observed=True).share.mean().reset_index()
                TABLES.mkdir(parents=True, exist_ok=True)
                lay.to_csv(TABLES / f"T10_by_layer_{m}.csv", index=False, float_format="%.6f")
        frames.append(o.frame())
    res = pd.concat(frames, ignore_index=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    t0 = flows(cores, sets)
    t0.to_csv(TABLES / "T0.csv", index=False)
    for t in sorted(res.table.unique(), key=lambda x: int(x[1:])):
        res[res.table == t].to_csv(TABLES / f"{t}.csv", index=False, float_format="%.5f")
    pred = {k: predictions(res[(res.dataset == k[0]) & (res.model == k[1])], k[0] == "coco") for k in cores}
    pd.DataFrame([dict(dataset=k[0], model=k[1], row=row, quantity=what, set=r.set, value=r.value, lo=r.lo, hi=r.hi, n_items=r.n_items, n_images=r.n_images,
                       predicted=crit, holds=ok, row_met=verdict(rr)[row]) for k, rr in pred.items() for row, what, r, crit, ok in rr]).to_csv(TABLES / "T12.csv", index=False, float_format="%.5f")
    figures(res, list(cores))

    audit = None
    if aud:
        k = ("fsa", M4)
        t = t13(cores[k], res[(res.dataset == k[0]) & (res.model == k[1])], pred[k], aud)
        t.to_csv(TABLES / "T13.csv", index=False, float_format="%.5f")
        pd.DataFrame(aud.flow()).to_csv(TABLES / "T13_sets.csv", index=False)
        pd.DataFrame(aud.agreement(), columns=AU.AGREEMENT_COLS).to_csv(TABLES / "T13_agreement.csv", index=False, float_format="%.5f")      # only a header without --audit2
        audit = t13_markdown(t, cores[k], aud)
    text = report(res, pred, t0, cores, missing, audit)
    (OUT / "V1_RESULTS.md").write_text(text)
    print(f"{len(res)} numbers; tables in {TABLES}, figures in {FIGS}, report {OUT / 'V1_RESULTS.md'} ({len(text) / 1e3:.0f} kB)")
    print(t12_markdown(pred))
    if audit:
        print(audit)
    print("V1 ANALYZE OK")


if __name__ == "__main__":
    main()
