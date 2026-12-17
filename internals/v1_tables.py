"""Tables T1 to T7 of the V1 brief (section 11), used by v1_fsa_tables.py (Stage 1) and v1_analyze.py
(Stage 7), so that both compute every measure the same way. No torch.

Input: one row per item and caption, with the columns of section 3 of internals/V1_BRIEF.md. A column that
a run does not have is treated as missing, and the measures that need it are left out.

Intervals: bootstrap over images (photos for FSA), 10,000 resamples, 95% percentile, seed 0. Every
statistic is a function of column sums over the same rows, so differences and ratios are paired within
item. The resamples are the ones of internals/analysis.py; here they are held as a matrix of counts.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import analysis as A

CTRL = ("ctrl1", "ctrl2", "ctrl3")
CAPTIONS = {   # display order and label of every caption either data set uses
    "none": "no caption", "human_names": "human, names X", "human_silent": "human, silent on X", "other_image": "another image's",
    "visual": "visual", "inferable": "inferable", "unrelated": "unrelated", "nonvisual": "non-visual", "answer": "answer-stating",
    "asserted": "There is a X.", "negated": "There is no X.", "mention": "The question is about a X.",
    "human_any": "human", "other_names": "another image's, names X"}
CELLS = {"clean": "ld_clean", "region only": "ld_ko_allbut", "rest only": "ld_ko_evidence", "nothing": "ld_ko_all"}
PUSH_CELLS = {"all visible": "ld_clean", "region only": "ld_ko_allbut", "rest only": "ld_ko_evidence", "nothing visible": "ld_ko_all",
              "region blurred": "ld_blur", "grey image": "ld_greyimg", "no image in prompt": "ld_textonly"}
IMAGE_STATES = {"image": "ld_clean", "attention blocked": "ld_ko_all", "no image in prompt": "ld_textonly", "grey image": "ld_greyimg"}
POOL = "every absent item"                  # the pooled group of T6; the FSA verdicts have a group of their own called `absent`
GROUP_LABEL = {"unchecked": "not checked", "absent": "checked: absent", "ambiguous": "checked: ambiguous", "present": "checked: present"}
PASSES = ["ld_clean", "ld_ko_evidence", "ld_ko_ctrl1", "ld_ko_ctrl2", "ld_ko_ctrl3", "ld_ko_allbut", "ld_ko_all", "ld_ko_evidence_b1",
          "ld_ko_ctrl1_b1", "ld_kd_evidence", "ld_kr_evidence", "ld_blur", "ld_greyfill", "ld_greyimg", "ld_textonly"]


# ---------------------------------------------------------------- bootstrap over images

@lru_cache(maxsize=12)
def _counts(n, n_boot=A.N_BOOT, seed=A.SEED):
    """How often each of n images is drawn in each resample, (n_boot, n): the draws of analysis._draws."""
    idx = A._draws(n, n_boot, seed)
    flat = np.bincount((idx + np.arange(n_boot)[:, None] * n).ravel(), minlength=n_boot * n)
    return flat.reshape(n_boot, n).astype(np.float64)


def boot(d, cols, fn):
    """(value, lo, hi) of fn({column: sum}) over the rows of d, resampling images."""
    g = d.groupby("lccn", sort=True)[list(cols)].sum()
    S = _counts(len(g)) @ g.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        point = fn({c: np.float64(g[c].sum()) for c in cols})      # not a Python float: a sum of 0 under a ratio then gives nan and no error
        v = np.asarray(fn({c: S[:, j] for j, c in enumerate(cols)}), dtype=float)
    v = np.where(np.isfinite(v), v, np.nan)
    lo, hi = np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


class Out:
    """Collects results as long rows. `tag` holds the columns that are the same for every row (dataset, model)."""

    def __init__(self, **tag):
        self.tag, self.rows = tag, []

    def add(self, table, sset, cond, measure, val, d, group="", unit="log-odds"):
        v, lo, hi = val
        self.rows.append(dict(**self.tag, table=table, set=sset, cond=cond, group=group, measure=measure, unit=unit,
                              value=v, lo=lo, hi=hi, n_items=int(d.item.nunique()), n_images=int(d.lccn.nunique())))
        return val

    def mean(self, table, sset, cond, d, col, measure=None, **kw):
        v = d[["item", "lccn", col]].dropna().assign(_n=1.0)
        if v.empty:
            return None
        return self.add(table, sset, cond, measure or col, boot(v, [col, "_n"], lambda s: s[col] / s["_n"]), v, **kw)

    def ratio(self, table, sset, cond, d, num, den, measure, **kw):
        """Ratio of the means of two columns over the same rows."""
        v = d[["item", "lccn"] + list(dict.fromkeys([num, den]))].dropna()
        if v.empty:
            return None
        return self.add(table, sset, cond, measure, boot(v, [num, den], lambda s: s[num] / s[den]), v, unit="ratio", **kw)

    def share(self, table, sset, cond, d, flag, measure, **kw):
        v = d[["item", "lccn"]].assign(_k=np.asarray(flag, dtype=float), _n=1.0)
        if v.empty:
            return None
        return self.add(table, sset, cond, measure, boot(v, ["_k", "_n"], lambda s: s["_k"] / s["_n"]), v, unit="share", **kw)

    def two_groups(self, table, sset, cond, a, b, col, measure, **kw):
        """Mean of col in the rows of a minus its mean in the rows of b, images resampled together."""
        a, b = a[["item", "lccn", col]].dropna(), b[["item", "lccn", col]].dropna()
        if a.empty or b.empty:
            return None
        v = pd.concat([a.assign(xa=a[col], na=1.0, xb=0.0, nb=0.0), b.assign(xa=0.0, na=0.0, xb=b[col], nb=1.0)])
        return self.add(table, sset, cond, measure,
                        boot(v, ["xa", "na", "xb", "nb"], lambda s: s["xa"] / s["na"] - s["xb"] / s["nb"]), v, **kw)

    def frame(self):
        return pd.DataFrame(self.rows)


# ---------------------------------------------------------------- derived columns (section 3)

def derive(raw):
    """Adds the derived quantities of section 3. Scores under `none` are joined per item for the pushes."""
    df = raw.copy()
    for c in PASSES:
        if c not in df:
            df[c] = np.nan
    ctrl = df[[f"ld_ko_{c}" for c in CTRL]]
    df["C"] = ctrl.rsub(df.ld_clean, axis=0).mean(axis=1)
    df["R1"] = df.ld_clean - df.ld_ko_evidence
    df["D"] = df.R1 - df.C
    df["R0"] = df.ld_ko_allbut - df.ld_ko_all
    df["S1"] = df.ld_clean - df.ld_ko_allbut
    df["S0"] = df.ld_ko_evidence - df.ld_ko_all
    df["W"] = df.ld_clean - df.ld_ko_all
    df["I"] = df.R1 - df.R0
    df["D_ctrl1"] = df.ld_ko_ctrl1 - df.ld_ko_evidence                # control 1 only, the items of D_ring
    df["D_ring"] = df.ld_ko_ctrl1_b1 - df.ld_ko_evidence_b1
    df["D_ctrl1"] = df.D_ctrl1.where(df.D_ring.notna())
    df["R1_ring"], df["C_ring"] = df.ld_clean - df.ld_ko_evidence_b1, df.ld_clean - df.ld_ko_ctrl1_b1
    df["blur_drop"], df["grey_drop"] = df.ld_clean - df.ld_blur, df.ld_clean - df.ld_greyfill
    # routes: the question and tail read the region directly; the vision-end token and the caption are the relay
    df["direct_open"], df["direct_blocked"] = df.ld_clean - df.ld_kd_evidence, df.ld_kr_evidence - df.ld_ko_evidence
    df["relay_open"], df["relay_blocked"] = df.ld_clean - df.ld_kr_evidence, df.ld_kd_evidence - df.ld_ko_evidence
    df["route_inter"] = df.direct_open - df.direct_blocked
    df["eff_ko_all"], df["eff_textonly"], df["eff_greyimg"] = df.ld_clean - df.ld_ko_all, df.ld_clean - df.ld_textonly, df.ld_clean - df.ld_greyimg
    df["n_ctrl"] = ctrl.notna().sum(axis=1)
    flip = (ctrl < 0).astype(float).where(ctrl.notna())
    df["flip_ctrl"] = flip.mean(axis=1)                               # share of the valid control sets whose block says no
    none = df[df.cond == "none"].drop_duplicates("item").set_index("item")
    for name, col in PUSH_CELLS.items():
        df[f"push {name}"] = df[col] - df.item.map(none[col])
    return df


def partner(i):
    assert i.endswith("_P"), i
    return i[:-2] + "_A"


def make_sets(df):
    """all: every present item. yes: ld_clean > 0 under none. main: yes, with at least two valid control sets.
    The absent side of a set is the absent items on the same images as its present items (predictions.md, version 5)."""
    P = df[(df.kind == "present") & (df.cond == "none")]
    yes, two = P.ld_clean > 0, P.n_ctrl >= 2
    s = {"all": set(P.item), "yes": set(P.item[yes]), "main": set(P.item[yes & two])}
    have = set(df.item[df.kind == "absent"])
    a = {k: {partner(i) for i in v} & have for k, v in s.items()}
    a["all"] = have                                                   # every absent item, whatever its present partner is
    return s, a


def conds_of(d):
    return [c for c in CAPTIONS if c in set(d.cond)]


# ---------------------------------------------------------------- the tables

def t1(o, d, sset):
    for c in conds_of(d):
        g = d[d.cond == c]
        for name, col in CELLS.items():
            o.mean("T1", sset, c, g, col, f"score, {name}")
        for m in ("R1", "R0", "S1", "S0", "W", "I"):
            o.mean("T1", sset, c, g, m)


def t2(o, d, sset):
    """Flips among the items that say yes under the same caption."""
    for c in conds_of(d):
        g = d[(d.cond == c) & (d.ld_clean > 0)]
        if g.empty:
            continue
        o.share("T2", sset, c, g, g.ld_ko_evidence < 0, "flip, region")
        gc = g[g.flip_ctrl.notna()]
        o.mean("T2", sset, c, gc, "flip_ctrl", "flip, control", unit="share")
        o.share("T2", sset, c, g, g.ld_ko_allbut < 0, "flip, rest")
        o.share("T2", sset, c, g, g.ld_ko_all < 0, "flip, whole image")
        k = g.assign(_d=(g.ld_ko_evidence < 0).astype(float) - (g.ld_ko_all < 0).astype(float))
        o.mean("T2", sset, c, k, "_d", "flip, region minus whole image", unit="share")


def on_none(d, c, col):
    """Rows of caption c with the same item's value under none beside it."""
    none = d[d.cond == "none"].set_index("item")[col]
    g = d[d.cond == c][["item", "lccn", col]]
    return g.assign(none=g.item.map(none))


def t3(o, d, sset):
    for c in conds_of(d):
        g = d[d.cond == c]
        for m, lab in (("R1", "R1"), ("C", "C"), ("D", "D"), ("D_ctrl1", "D, control 1 only"), ("D_ring", "D, grown by one cell")):
            o.mean("T3", sset, c, g, m, lab)
            if c != "none" and m != "C":
                o.ratio("T3", sset, c, on_none(d, c, m), m, "none", f"{lab}, share of none")
                w = on_none(d, c, m)
                o.mean("T3", sset, c, w.assign(_x=w[m] - w["none"]), "_x", f"{lab}, change from none")


def t4(o, d, sset):
    for c in conds_of(d):
        if c == "none":
            continue
        g = d[d.cond == c]
        for name in PUSH_CELLS:
            if o.mean("T4", sset, c, g, f"push {name}", f"push, {name}") and name != "all visible":
                o.ratio("T4", sset, c, g, f"push {name}", "push all visible", f"push, {name}, over all visible")


def t5(o, d, sset):
    for c in conds_of(d):
        g = d[d.cond == c]
        for name, col in IMAGE_STATES.items():
            o.mean("T5", sset, c, g, col, f"score, {name}")
            v = g[g[col].notna()]
            if len(v):
                o.share("T5", sset, c, v, v[col] > 0, f"yes rate, {name}")
        for b, lab in (("eff_ko_all", "attention blocked"), ("eff_textonly", "no image in prompt"), ("eff_greyimg", "grey image")):
            o.mean("T5", sset, c, g, b, f"image effect against {lab}")
        o.mean("T5", sset, c, g.assign(_x=g.eff_greyimg - g.eff_ko_all), "_x", "image effect, grey image minus attention blocked")


def t6(o, P, N, sset, group_col, groups, pairs=False):
    """Push of `asserted` for present items P and absent items N, with the image and with every image token
    blocked; yes rates of the absent items, pooled (POOL) and per value of group_col. With `pairs`, the rows
    "present minus absent" use only the pairs of which both items are there."""
    a, b = P[P.cond == "asserted"], N[N.cond == "asserted"]
    a2, b2 = a, b
    if pairs:
        both = set(a.item.map(partner)) & set(b.item)
        a2, b2 = a[a.item.map(partner).isin(both)], b[b.item.isin(both)]
    for name in ("all visible", "nothing visible"):
        o.mean("T6", sset, "asserted", a, f"push {name}", f"push, {name}", group="present")
        o.mean("T6", sset, "asserted", b, f"push {name}", f"push, {name}", group=POOL)
        o.two_groups("T6", sset, "asserted", a2, b2, f"push {name}", f"push, {name}, present minus absent", group="present and absent")
    for raw in [None] + list(groups):
        g_name = POOL if raw is None else GROUP_LABEL.get(raw, raw)
        for c in conds_of(N):
            g = N[(N.cond == c) & (True if raw is None else N[group_col] == raw)]
            if g.empty:
                continue
            for name, col in (("all visible", "ld_clean"), ("nothing visible", "ld_ko_all")):
                o.share("T6", sset, c, g, g[col] > 0, f"yes rate, {name}", group=g_name)
                o.mean("T6", sset, c, g, col, f"score, {name}", group=g_name)
            if c != "none" and (raw is not None or c != "asserted"):     # the pooled push of `asserted` is above
                for name in ("all visible", "nothing visible"):
                    o.mean("T6", sset, c, g, f"push {name}", f"push, {name}", group=g_name)


def t7(o, d, sset):
    for c in conds_of(d):
        g = d[(d.cond == c) & d.ld_kr_evidence.notna()]
        if g.empty:
            continue
        for lab, col in (("both open", "ld_clean"), ("direct blocked", "ld_kd_evidence"), ("relay blocked", "ld_kr_evidence"),
                         ("both blocked", "ld_ko_evidence")):
            o.mean("T7", sset, c, g, col, f"score, {lab}")
        for lab, col in (("direct route, relay open", "direct_open"), ("direct route, relay blocked", "direct_blocked"),
                         ("relay route, direct open", "relay_open"), ("relay route, direct blocked", "relay_blocked"),
                         ("interaction", "route_inter")):
            o.mean("T7", sset, c, g, col, lab)


def core_tables(o, df, group_col, groups, sets=("all", "main"), extra_absent=None, pairs=False):
    """T1 to T7 on each set. Returns the set definitions. pairs: see t6, for the audited FSA items."""
    present, absent = make_sets(df)
    for s in sets:
        d, n = df[df.item.isin(present[s])], df[df.item.isin(absent[s])]
        if extra_absent is not None:
            n = extra_absent(n)
        for t in (t1, t2, t3, t4, t5, t7):
            t(o, d, s)
        if len(n):
            t6(o, d, n, s, group_col, groups, pairs)
    return present, absent


# ---------------------------------------------------------------- printing

def fmt(r, nd=2):
    """'+1.23 [+0.98, +1.50]' from a result row; shares as percentages, a difference of two shares in points."""
    if r is None or not np.isfinite(r.value):
        return "n/a"
    if r.unit == "share" and " minus " in r.measure:
        return f"{100 * r.value:+.1f} points [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]"
    if r.unit == "share":
        return f"{100 * r.value:.1f}% [{100 * r.lo:.1f}, {100 * r.hi:.1f}]"
    if r.unit == "share of attention":
        return f"{100 * r.value:.2f}% [{100 * r.lo:.2f}, {100 * r.hi:.2f}]"
    if r.unit == "ratio":
        k = 3 if r.hi - r.lo < 0.02 else 2                            # a narrow interval needs the third decimal to show
        return f"{r.value:.{k}f} [{r.lo:.{k}f}, {r.hi:.{k}f}]"
    return f"{r.value:+.{nd}f} [{r.lo:+.{nd}f}, {r.hi:+.{nd}f}]"


def grid(res, table, sset, measures, group="", conds=None):
    """Markdown rows: one per caption, one column per measure, with n items and images."""
    d = res[(res.table == table) & (res["set"] == sset) & (res.group == group)]
    if d.empty:
        return []
    out = []
    for c in conds or [c for c in CAPTIONS if c in set(d.cond)]:
        g = d[d.cond == c]
        if g.empty:
            continue
        look = {r.measure: r for r in g.itertuples()}
        used = [look[m] for m in measures if m in look]
        if not used:
            continue
        n = sorted({(r.n_items, r.n_images) for r in used}, reverse=True)
        out.append([f"`{c}`"] + [fmt(look.get(m)) for m in measures] + ["; ".join(f"{a}, {b}" for a, b in n)])
    return out


def md(title, header, rows):
    if not rows:
        return ""
    lines = [f"#### {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]) + "\n"


def core_markdown(res, sset, label, absent_groups):
    """T1 to T7 for one set as markdown."""
    L, n = [], "Items, images"
    one = lambda t, title, ms, heads: L.append(md(f"{t}. {title} ({label})", ["Caption"] + heads + [n], grid(res, t, sset, ms)))  # noqa: E731
    one("T1", "Mean score in the four access cells", [f"score, {c}" for c in CELLS], ["All visible", "Region only", "Rest only", "Nothing visible"])
    one("T1", "Region and rest effects", ["R1", "R0", "S1", "S0", "W", "I"], ["R1", "R0", "S1", "S0", "W", "I = R1 - R0"])
    one("T2", "Share of yes answers that turn to no", ["flip, region", "flip, control", "flip, rest", "flip, whole image", "flip, region minus whole image"],
        ["Region blocked", "Control blocked", "Rest blocked", "Whole image blocked", "Region minus whole image"])
    one("T3", "Region block net of the control block", ["R1", "C", "D", "D, share of none", "D, change from none"],
        ["R1", "C", "D = R1 - C", "D over D under `none`", "D minus D under `none`"])
    one("T3", "The same with both sets grown by one cell (control 1 only)", ["D, control 1 only", "D, control 1 only, share of none",
        "D, grown by one cell", "D, grown by one cell, share of none"], ["D, not grown", "over `none`", "D, grown", "over `none`"])
    one("T4", "Push of the caption: score under it minus score under `none`", [f"push, {c}" for c in PUSH_CELLS],
        ["All visible", "Region only", "Rest only", "Nothing visible", "Region blurred", "Grey image", "No image in prompt"])
    one("T4", "Push over the push with all visible", [f"push, {c}, over all visible" for c in PUSH_CELLS if c != "all visible"],
        ["Region only", "Rest only", "Nothing visible", "Region blurred", "Grey image", "No image in prompt"])
    one("T5", "Mean score by how the image is removed", [f"score, {c}" for c in IMAGE_STATES], ["Image", "Attention blocked", "No image in prompt", "Grey image"])
    one("T5", "Yes rate by how the image is removed", [f"yes rate, {c}" for c in IMAGE_STATES], ["Image", "Attention blocked", "No image in prompt", "Grey image"])
    one("T5", "Image effect against each baseline", ["image effect against attention blocked", "image effect against no image in prompt",
        "image effect against grey image", "image effect, grey image minus attention blocked"],
        ["Attention blocked", "No image in prompt", "Grey image", "Grey image minus attention blocked"])
    d = res[(res.table == "T6") & (res["set"] == sset)]
    rows = [[r.measure, r.group, fmt(r), f"{r.n_items}, {r.n_images}"] for r in d.itertuples()
            if r.cond == "asserted" and r.measure.startswith("push") and r.group in ("present", POOL, "present and absent")]
    L.append(md(f"T6. Push of `asserted`, present and absent items ({label})", ["Push", "Items", "Value", n], rows))
    rows = []
    for g in [POOL] + [GROUP_LABEL.get(x, x) for x in absent_groups]:
        for r in grid(res, "T6", sset, ["yes rate, all visible", "yes rate, nothing visible", "score, all visible", "score, nothing visible"], group=g):
            rows.append([g] + r)
    L.append(md(f"T6. Absent items: yes rate and mean score ({label})",
                ["Group", "Caption", "Yes, all visible", "Yes, nothing visible", "Score, all visible", "Score, nothing visible", n], rows))
    one("T7", "Routes from the region: scores", ["score, both open", "score, direct blocked", "score, relay blocked", "score, both blocked"],
        ["Both open", "Direct blocked", "Relay blocked", "Both blocked"])
    one("T7", "Routes from the region: effects", ["direct route, relay open", "direct route, relay blocked", "relay route, direct open",
        "relay route, direct blocked", "interaction"], ["Direct, relay open", "Direct, relay blocked", "Relay, direct open", "Relay, direct blocked", "Interaction"])
    return "\n".join(x for x in L if x)
