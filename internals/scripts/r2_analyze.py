"""R2 analysis (brief R2 steps 3 to 13, with Rach's additions of 14 December).

Reads internals/results/knockout.parquet as internals/scripts/r2_run.py wrote it, adds the derived columns of 8.7,
support_all, veto_all and drop_h, DJ's scores and his eye-check flags, and writes the table back.
It then prints every table as markdown (for LOG.md) and writes

  internals/report/knockout_summary.csv   every reported number: table, set, cond, group, measure, n, value, lo, hi
  fig_D_by_caption.png, fig_D_vs_textpred.png, fig_additivity.png, fig_support_veto.png
                                          in internals/report/ (harness.FIGS)
  internals/heads_split.json              the discovery and held-out items for R2b and R5

Intervals: bootstrap over photos, 10,000 resamples, 95% percentile; differences are paired within item.
The script ends by asserting the Done-when checks and the gate.

    sbatch internals/slurm/cpu_py.sh internals/scripts/r2_analyze.py
    ... r2_analyze.py --partial     a test on an unfinished table: writes only to logs/r2_partial/
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import analysis as A  # noqa: E402
import harness as H  # noqa: E402
from vlm_context import config  # noqa: E402

# DJ's labels, colours and axis style (brief rule 14), loaded from his script without changing it
_spec = importlib.util.spec_from_file_location("dj_analyze", REPO / "scripts" / "analyze.py")
DJ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DJ)
LABEL, SLOTS = DJ.LABEL, DJ.SLOTS
S1, S2, S3 = SLOTS[:3]

CONDS = config.CONDITIONS
CAPS = [c for c in CONDS if c != "none"]
TABLE = H.RESULTS / "knockout.parquet"
TARGETS = ("evidence", "ctrl1", "ctrl2", "ctrl3", "all", "allbut")
ADDED = ([f"loss_{t}" for t in TARGETS] + ["loss_kd_evidence", "loss_kd_all", "loss_ctrl", "D", "text_pred", "relay", "C",
         "interaction", "support_all", "veto_all", "drop_h", "dj_orig", "dj_erased", "dj_control", "dj_drop",
         "dj_control_drop", "dj_net_drop", "dj_textonly", "d1", "c1"])
SET_LABEL = dict(matched="all matched items", valid_ctrl="items with a valid control set", clean_yes="matched items that say yes",
                 present_all="present, all", primary="present, primary", absent="absent partners", absent_strict="absent partners, no ambiguous")
SUMMARY = []


# ---------------------------------------------------------------- small helpers

def note(table, sset, cond, measure, value, lo=np.nan, hi=np.nan, n_rows=np.nan, n_items=np.nan, n_photos=np.nan, group=""):
    SUMMARY.append(dict(table=table, set=sset, cond=cond, group=group, measure=measure, n_rows=n_rows, n_items=n_items,
                        n_photos=n_photos, value=value, lo=lo, hi=hi))
    return value, lo, hi


def _n(v):
    return dict(n_rows=len(v), n_items=v.item.nunique(), n_photos=v.lccn.nunique())


def mean_of(table, sset, cond, d, col, measure=None, group=""):
    v = d[["item", "lccn", col]].dropna()
    if v.empty:
        return note(table, sset, cond, measure or col, np.nan, group=group, **_n(v))
    return note(table, sset, cond, measure or col, *A.boot_mean(v, col), group=group, **_n(v))


def share_of(table, sset, cond, d, flag, measure, group=""):
    v = d[["item", "lccn"]].assign(_k=np.asarray(flag, float), _n=1.0)
    return note(table, sset, cond, measure, *A.boot_ratio(v, lambda s: s["_k"] / s["_n"], ["_k", "_n"]), group=group, **_n(v))


def ratio_of(table, sset, cond, d, num, den, measure, group="", one_minus=False):
    """Ratio of the means of two columns over the same rows (1 minus it when one_minus)."""
    v = d[["item", "lccn", num, den]].dropna()
    fn = (lambda s: 1 - s[num] / s[den]) if one_minus else (lambda s: s[num] / s[den])
    return note(table, sset, cond, measure, *A.boot_ratio(v, fn, [num, den]), group=group, **_n(v))


def corr_of(table, sset, cond, d, a, b, measure=None, group=""):
    v = d[["item", "lccn", a, b]].dropna()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = A.boot_stat(v, [a, b], lambda x: A.spearman(x[a], x[b]))
    return note(table, sset, cond, measure or f"spearman({a}, {b})", *r, group=group, **_n(v))


def wide(d, col):
    """One row per item, one column per caption, plus lccn."""
    w = d.pivot(index="item", columns="cond", values=col)
    w.columns.name = None
    w["lccn"] = d.drop_duplicates("item").set_index("item").lccn.reindex(w.index)
    return w.reset_index()


def f(t, nd=2, pct=False):
    """'+1.23 [+0.98, +1.50]' from (value, lo, hi); shares as percentages."""
    v, lo, hi = t
    if v is None or not np.isfinite(v):
        return "n/a"
    if pct:
        return f"{100 * v:.1f}%" + (f" [{100 * lo:.1f}, {100 * hi:.1f}]" if np.isfinite(lo) else "")
    return f"{v:+.{nd}f}" + (f" [{lo:+.{nd}f}, {hi:+.{nd}f}]" if np.isfinite(lo) else "")


def md(title, header, rows):
    print(f"\n#### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    sys.stdout.flush()


def cnt(d):
    return f"{d.item.nunique()} items, {d.lccn.nunique()} photos"


# ---------------------------------------------------------------- the table

def build(raw):
    """Brief R2 steps 3 to 5: derived columns, DJ's scores, his eye-check flags."""
    df = raw.copy()
    for t in TARGETS:
        df[f"loss_{t}"] = df.ld_clean - df[f"ld_ko_{t}"]
    df["loss_kd_evidence"] = df.ld_clean - df.ld_kd_evidence
    df["loss_kd_all"] = df.ld_clean - df.ld_kd_all
    df["loss_ctrl"] = df[["loss_ctrl1", "loss_ctrl2", "loss_ctrl3"]].mean(axis=1)   # over the valid control sets
    df["D"] = df.loss_evidence - df.loss_ctrl
    df["text_pred"] = df.ld_ko_all
    df["relay"] = (1 - df.loss_kd_evidence / df.loss_evidence).where(df.loss_evidence > 0.5)
    df["C"] = df.ld_clean - df.ld_kc
    df["interaction"] = (df.ld_clean - df.ld_ko_evidence) - (df.ld_kc - df.ld_ko_evidence_kc)
    present = df.kind == "present"
    df["support_all"] = (df.ld_clean - df.ld_ko_all).where(present)
    df["veto_all"] = df.ld_ko_all - df.ld_blur
    df["drop_h"] = df.ld_clean - df.ld_blur

    erase, text = H.dj_rows("erase.jsonl"), H.dj_rows("textonly.jsonl")
    keys = (df.item + "|" + df.cond).tolist()
    get = lambda src, k: src[k]["logodds"] if k in src else np.nan  # noqa: E731
    df["dj_orig"] = [get(erase, k + "|orig") for k in keys]
    df["dj_erased"] = [get(erase, k + "|erased") for k in keys]
    df["dj_control"] = [get(erase, k + "|control") for k in keys]
    df["dj_drop"] = df.dj_orig - df.dj_erased
    df["dj_control_drop"] = df.dj_orig - df.dj_control
    df["dj_net_drop"] = df.dj_drop - df.dj_control_drop
    df["dj_textonly"] = [get(text, k + "|text") for k in keys]

    d1, c1 = H.verdicts("d1", "another_x_outside"), H.verdicts("c1", "verdict")
    assert set(d1.values()) <= {"yes", "no", "unclear"} and set(c1.values()) <= {"present", "absent", "ambiguous"}
    df["d1"] = [d1.get(i, "unchecked") if k == "present" else None for i, k in zip(df.item, df.kind)]
    df["c1"] = [c1.get(i, "unchecked") if k == "absent" else None for i, k in zip(df.item, df.kind)]
    assert list(df.columns) == list(raw.columns) + ADDED
    return df


def with_helpers(df):
    """Columns used below and not stored."""
    none = df[df.cond == "none"].set_index("item")
    df = df.copy()
    df["ld_clean_none"] = df.item.map(none.ld_clean)
    df["ld_ko_all_none"] = df.item.map(none.ld_ko_all)
    df["shift"] = df.ld_clean - df.ld_clean_none                # the caption's push, image readable
    df["shift_ko_all"] = df.ld_ko_all - df.ld_ko_all_none       # the caption's push, image blocked
    df["kc_minus_none"] = df.ld_kc - df.ld_clean_none
    df["abs_kc_minus_none"] = df.kc_minus_none.abs()
    df["C_ev_blocked"] = df.ld_ko_evidence - df.ld_ko_evidence_kc
    df["C_all_blocked"] = df.ld_ko_all - df.ld_ko_all_kc
    df["ev_minus_all"] = df.loss_evidence - df.loss_all
    df["drop_h_minus_dj"] = df.drop_h - df.dj_drop
    df["blur_ev_minus_allbut"] = df.ld_blur_ko_evidence - df.ld_blur_ko_allbut
    df["blur_minus_blur_ko_evidence"] = df.ld_blur - df.ld_blur_ko_evidence   # what reading the blurred patch adds
    df["blur_minus_blur_ko_allbut"] = df.ld_blur - df.ld_blur_ko_allbut       # what reading the rest adds
    cols = ["ld_ko_ctrl1", "ld_ko_ctrl2", "ld_ko_ctrl3"]
    df["flip_ctrl"] = (df[cols] < 0).astype(float).where(df[cols].notna().to_numpy()).mean(axis=1)
    return df


def make_sets(df):
    """Brief R2 step 6. Prints the item and photo counts after each filter."""
    P = df[(df.kind == "present") & (df.cond == "none")]
    Ab = df[(df.kind == "absent") & (df.cond == "none")]
    yes, ctrl, d1ok = P.ld_clean > 0, P.n_valid_controls >= 1, P.d1 != "yes"
    S = dict(matched=set(P.item), clean_yes=set(P.item[yes]), valid_ctrl=set(P.item[ctrl]),
             present_all=set(P.item[yes & ctrl]), primary=set(P.item[yes & ctrl & d1ok]),
             absent=set(Ab.item[Ab.c1 != "present"]), absent_strict=set(Ab.item[~Ab.c1.isin(["present", "ambiguous"])]))
    rows = [["matched present items", cnt(P)],
            ["with `ld_clean > 0` under `none`", cnt(P[yes])],
            ["and at least one valid control set: present, all", cnt(P[yes & ctrl])],
            ["and `d1` not `yes`: present, primary", cnt(P[yes & ctrl & d1ok])],
            ["matched items with at least one valid control set (no other filter)", cnt(P[ctrl])],
            ["absent partners", cnt(Ab)],
            ["with `c1` not `present`: absent", cnt(Ab[Ab.c1 != "present"])],
            ["and `c1` not `ambiguous`", cnt(Ab[~Ab.c1.isin(["present", "ambiguous"])])]]
    md("Analysis sets: count after each filter", ["Filter", "Count"], rows)
    md(f"Flags on the {len(P)} matched present items", ["Flag", "Counts"],
       [["`ctrl_status`", ", ".join(f"{k} {v}" for k, v in P.ctrl_status.value_counts().items())],
        ["`d1`", ", ".join(f"{k} {v}" for k, v in P.d1.value_counts().items())],
        ["`d1` within present, all", ", ".join(f"{k} {v}" for k, v in P[yes & ctrl].d1.value_counts().items())],
        ["`c1` of the absent partners", ", ".join(f"{k} {v}" for k, v in Ab.c1.value_counts().items())]])
    for k, ids in S.items():
        d = df[df.item.isin(ids) & (df.cond == "none")]
        note("sets", k, "none", "count", len(ids), n_rows=len(d), n_items=d.item.nunique(), n_photos=d.lccn.nunique())
    return S


# ---------------------------------------------------------------- E1

def e1(P, S):
    none = P[P.cond == "none"]
    rows = []
    for name in ("primary", "present_all", "valid_ctrl", "matched"):
        d = none[none.item.isin(S[name])]
        has = name != "matched"
        r = [SET_LABEL[name], cnt(d), f(mean_of("E1", name, "none", d, "loss_evidence")),
             f(mean_of("E1", name, "none", d, "loss_ctrl")) if has else "n/a",
             f(mean_of("E1", name, "none", d, "D")) if has else "n/a",
             f(mean_of("E1", name, "none", d, "loss_all")), f(mean_of("E1", name, "none", d, "loss_allbut")),
             f(share_of("E1", name, "none", d, d.loss_allbut > d.loss_evidence, "share loss_allbut > loss_evidence"), pct=True)]
        rows.append(r)
    md("E1, under `none`: mean loss in log-odds", ["Set", "Count", "`loss_evidence`", "`loss_ctrl`", "D", "`loss_all`",
                                                  "`loss_allbut`", "Share with `loss_allbut > loss_evidence`"], rows)

    rows = []
    for name in ("primary", "present_all", "clean_yes"):
        d = none[none.item.isin(S[name])]
        assert (d.ld_clean > 0).all()
        dc, d1c = d[d.flip_ctrl.notna()], d[d.ld_ko_ctrl1.notna()]
        rows.append([SET_LABEL[name], cnt(d),
                     f(share_of("E1 flips", name, "none", d, d.ld_ko_evidence < 0, "flip rate, evidence"), pct=True),
                     f(mean_of("E1 flips", name, "none", dc, "flip_ctrl", "flip rate, control sets"), pct=True) + f" ({len(dc)} items)",
                     f(share_of("E1 flips", name, "none", d1c, d1c.ld_ko_ctrl1 < 0, "flip rate, ctrl1"), pct=True) + f" ({len(d1c)} items)",
                     f(share_of("E1 flips", name, "none", d, d.ld_ko_all < 0, "flip rate, all image tokens"), pct=True),
                     f(share_of("E1 flips", name, "none", d, d.ld_ko_allbut < 0, "flip rate, all but evidence"), pct=True)])
    md("E1, under `none`: share of yes answers that turn to no", ["Set", "Count", "K-full(evidence)", "K-full(control), mean over valid sets",
                                                                "K-full(ctrl1), items with a valid ctrl1", "K-full(all)", "K-full(allbut)"], rows)

    rows = []
    for name in ("primary", "present_all"):
        d = none[none.item.isin(S[name])].copy()
        d["tercile"] = pd.qcut(d.box_area, 3, labels=["small", "medium", "large"])
        for t in ("small", "medium", "large"):
            g = d[d.tercile == t]
            rows.append([SET_LABEL[name], t, cnt(g), f"{g.box_area.min():.3f} to {g.box_area.max():.3f}",
                         f(mean_of("E1 by box_area tercile", name, "none", g, "D", group=t)),
                         f(mean_of("E1 by box_area tercile", name, "none", g, "loss_evidence", group=t)),
                         f(mean_of("E1 by box_area tercile", name, "none", g, "loss_ctrl", group=t))])
    md("E1, under `none`: D by `box_area` tercile", ["Set", "Tercile", "Count", "`box_area`", "D", "`loss_evidence`", "`loss_ctrl`"], rows)

    rows = []
    for name in ("present_all", "valid_ctrl", "matched"):
        d = none[none.item.isin(S[name])]
        groups = [("`d1` = yes", d.d1 == "yes"), ("the rest", d.d1 != "yes"), ("`d1` = no", d.d1 == "no"),
                  ("`d1` = unclear", d.d1 == "unclear"), ("unchecked", d.d1 == "unchecked")]
        for gname, flag in groups:
            g = d[flag]
            rows.append([SET_LABEL[name], gname, cnt(g),
                         f(mean_of("E1 by d1", name, "none", g, "D", group=gname)) if name != "matched" else "n/a",
                         f(mean_of("E1 by d1", name, "none", g, "loss_evidence", group=gname)),
                         f(mean_of("E1 by d1", name, "none", g, "ld_clean", group=gname))])
        col = "D" if name != "matched" else "loss_evidence"
        dif = note("E1 by d1", name, "none", f"{col}: d1 = yes minus the rest", *A.boot_two_groups(d, col, d.d1 == "yes", d.d1 != "yes"))
        rows.append([SET_LABEL[name], f"`d1` = yes minus the rest, {col}", "", f(dif) if col == "D" else "", f(dif) if col != "D" else "", ""])
    md("E1, under `none`: items with another X outside the boxes (`d1` = yes) against the rest",
       ["Set", "Group", "Count", "D", "`loss_evidence`", "`ld_clean`"], rows)

    chk = none[none.d1.isin(["yes", "no", "unclear"])]
    y, n = chk.d1 == "yes", chk.d1 == "no"
    ratio = note("E1 by d1", "DJ's 78 checked items", "none", "loss_evidence: d1 = yes over d1 = no",
                 *A.boot_two_groups(chk, "loss_evidence", y, n, how="ratio"))
    dif = note("E1 by d1", "DJ's 78 checked items", "none", "loss_evidence: d1 = yes minus d1 = no",
               *A.boot_two_groups(chk, "loss_evidence", y, n))
    md("E1, version 3 row: within the items DJ checked, under `none`", ["Group", "Count", "`loss_evidence`", "`ld_clean`", "`drop_h`", "DJ's drop"],
       [[g, cnt(chk[fl]), f(mean_of("E1 by d1", "DJ's 78 checked items", "none", chk[fl], "loss_evidence", group=g)),
         f(mean_of("E1 by d1", "DJ's 78 checked items", "none", chk[fl], "ld_clean", group=g)),
         f(mean_of("E1 by d1", "DJ's 78 checked items", "none", chk[fl], "drop_h", group=g)),
         f(mean_of("E1 by d1", "DJ's 78 checked items", "none", chk[fl], "dj_drop", group=g))]
        for g, fl in (("`d1` = yes", y), ("`d1` = no", n), ("`d1` = unclear", chk.d1 == "unclear"))]
       + [["yes over no, ratio of means", "", f"{ratio[0]:.2f} [{ratio[1]:.2f}, {ratio[2]:.2f}]", "", "", ""], ["yes minus no", "", f(dif), "", "", ""]])


# ---------------------------------------------------------------- E2

def per_caption(table, name, d, col, rows_out, label):
    """Mean of `col` per caption with its paired change from `none` and the ratio of means to `none`."""
    w = wide(d, col)
    out = {}
    for c in CONDS:
        g = d[d.cond == c]
        m = mean_of(table, name, c, g, col)
        if c == "none":
            ch = rt = (np.nan, np.nan, np.nan)
        else:
            ch = mean_of(table, name, c, w.assign(_x=w[c] - w["none"]), "_x", f"{col}: change from none")
            rt = ratio_of(table, name, c, w, c, "none", f"{col}: ratio of means to none")
        out[c] = (m, ch, rt)
        rows_out.append([SET_LABEL[name], label, LABEL[c].replace("\n", " "), cnt(g), f(m), f(ch), f(rt, pct=True) if c != "none" else ""])
    return out


def e2(P, S):
    res = {}
    for name in ("primary", "present_all", "valid_ctrl"):
        d = P[P.item.isin(S[name])]
        rows = []
        res[name, "D"] = per_caption("E2", name, d, "D", rows, "D")
        res[name, "dj_net_drop"] = per_caption("E2", name, d, "dj_net_drop", rows, "DJ's net drop")
        res[name, "loss_evidence"] = per_caption("E2", name, d, "loss_evidence", rows, "`loss_evidence`")
        res[name, "loss_ctrl"] = per_caption("E2", name, d, "loss_ctrl", rows, "`loss_ctrl`")
        md(f"E2, {SET_LABEL[name]}: per caption, with the paired change from `none`",
           ["Set", "Measure", "Caption", "Count", "Mean", "Change from `none`", "Ratio of means to `none`"], rows)
    d = P[P.item.isin(S["matched"])]
    rows = []
    for col, lab in (("loss_evidence", "`loss_evidence`"), ("dj_drop", "DJ's drop"), ("loss_all", "`loss_all`"), ("drop_h", "`drop_h`")):
        res["matched", col] = per_caption("E2", "matched", d, col, rows, lab)
    md("E2, all 208 matched items: raw losses per caption, with the paired change from `none`",
       ["Set", "Measure", "Caption", "Count", "Mean", "Change from `none`", "Ratio of means to `none`"], rows)

    rows = []
    for name in ("matched", "primary", "present_all", "valid_ctrl"):
        dd = P[P.item.isin(S[name])]
        for c in CONDS:
            g = dd[dd.cond == c]
            rows.append([SET_LABEL[name], LABEL[c].replace("\n", " "), cnt(g), f(mean_of("E2 box against whole image", name, c, g, "loss_evidence")),
                         f(mean_of("E2 box against whole image", name, c, g, "loss_all")),
                         f(mean_of("E2 box against whole image", name, c, g, "ev_minus_all", "loss_evidence minus loss_all")),
                         f(share_of("E2 box against whole image", name, c, g, g.loss_evidence > g.loss_all, "share loss_evidence > loss_all"), pct=True)])
    md("E2, version 4 row: blocking the box against blocking the whole image", ["Set", "Caption", "Count", "`loss_evidence`", "`loss_all`",
                                                                             "`loss_evidence - loss_all`", "Share with `loss_evidence > loss_all`"], rows)

    rows = []
    for name, col in (("primary", "D"), ("present_all", "D"), ("valid_ctrl", "D"), ("matched", "loss_evidence")):
        dd = P[P.item.isin(S[name])]
        r = [SET_LABEL[name], col, f"{len(dd.dropna(subset=[col]))} item-captions", f(corr_of("E2 text_pred", name, "all", dd, "text_pred", col), nd=3)]
        r += [f(corr_of("E2 text_pred", name, c, dd[dd.cond == c], "text_pred", col), nd=2).split(" [")[0] for c in CONDS]
        rows.append(r)
    md("E2: Spearman between `text_pred` and the loss, over all item-captions and within each caption",
       ["Set", "Loss", "Rows", "All item-captions"] + [LABEL[c].replace("\n", " ") for c in CONDS], rows)

    rows = []
    for name in ("primary", "present_all"):
        dd = P[P.item.isin(S[name])]
        w = wide(dd, "D")
        for c in CAPS:
            g = dd[dd.cond == c][["item", "lccn", "text_pred"]].merge(w[["item", c, "none"]], on="item", validate="one_to_one")
            g["_x"] = g[c] - g["none"]
            hi = (g.text_pred > g.text_pred.median()).to_numpy()
            rows.append([SET_LABEL[name], LABEL[c].replace("\n", " "), f"{g.text_pred.median():+.2f}",
                         f(mean_of("E2 change in D by text_pred half", name, c, g[hi], "_x", "D: change from none", group="text_pred above the caption's median")),
                         f(mean_of("E2 change in D by text_pred half", name, c, g[~hi], "_x", "D: change from none", group="text_pred at or below the median")),
                         f(note("E2 change in D by text_pred half", name, c, "D: change from none, upper half minus lower half",
                                *A.boot_two_groups(g, "_x", hi, ~hi)))])
    md("E2: change in D from `none`, items split at the caption's median `text_pred`",
       ["Set", "Caption", "Median `text_pred`", "Upper half", "Lower half", "Upper minus lower"], rows)

    rows = []
    for name in ("primary", "present_all", "valid_ctrl"):
        dd = P[P.item.isin(S[name])].copy()
        dd["q"] = pd.qcut(dd.text_pred, 5, labels=False) + 1
        for q in range(1, 6):
            g = dd[dd.q == q]
            rows.append([SET_LABEL[name], q, len(g), f"{g.text_pred.min():+.2f} to {g.text_pred.max():+.2f}",
                         f(mean_of("E2 text_pred quintile", name, "all", g, "text_pred", group=f"q{q}")).split(" [")[0],
                         f(mean_of("E2 text_pred quintile", name, "all", g, "D", group=f"q{q}")),
                         f(mean_of("E2 text_pred quintile", name, "all", g, "loss_evidence", group=f"q{q}")),
                         f"{100 * g.cond.isin(['answer', 'asserted']).mean():.0f}%"])
    md("E2: quintile means of D by `text_pred`, over item-captions",
       ["Set", "Quintile", "Rows", "`text_pred`", "Mean `text_pred`", "D", "`loss_evidence`", "Share of rows under `answer` or `asserted`"], rows)
    return res


# ---------------------------------------------------------------- E3

def e3(P, S):
    rows = []
    for name in ("primary", "present_all", "matched"):
        d = P[P.item.isin(S[name])]
        for c in CONDS:
            g = d[d.cond == c]
            r = g[g.relay.notna()]
            rows.append([SET_LABEL[name], LABEL[c].replace("\n", " "), f"{len(r)} of {len(g)}",
                         f(mean_of("E3", name, c, r, "relay"), pct=True), f"{100 * r.relay.median():.1f}%",
                         f(ratio_of("E3", name, c, r, "loss_kd_evidence", "loss_evidence", "relay, pooled over items with loss_evidence > 0.5", one_minus=True), pct=True),
                         f(mean_of("E3", name, c, g, "loss_kd_evidence")), f(mean_of("E3", name, c, g, "loss_evidence")),
                         f(mean_of("E3", name, c, g, "loss_kd_all")), f(mean_of("E3", name, c, g, "loss_all"))])
    md("E3: relay share per caption (`relay` only where `loss_evidence > 0.5`)",
       ["Set", "Caption", "Items with `loss_evidence > 0.5`", "Mean `relay`", "Median", "1 - sum of K-direct loss / sum of K-full loss, same items",
        "K-direct(evidence) loss, all items", "`loss_evidence`, all items", "K-direct(all) loss", "`loss_all`"], rows)


# ---------------------------------------------------------------- E3b

def e3b(P, Ab, S):
    rows, cells = [], []
    for name in ("primary", "present_all", "matched"):
        d = P[P.item.isin(S[name])]
        for c in CAPS:
            g = d[d.cond == c]
            rows.append([SET_LABEL[name], LABEL[c].replace("\n", " "), cnt(g), f(mean_of("E3b", name, c, g, "C")),
                         f(mean_of("E3b", name, c, g, "kc_minus_none", "ld_kc minus clean ld under none")),
                         f(mean_of("E3b", name, c, g, "abs_kc_minus_none", "abs(ld_kc minus clean ld under none)")).split(" [")[0],
                         f(mean_of("E3b", name, c, g, "interaction")), f(mean_of("E3b", name, c, g, "C_ev_blocked", "C with the evidence blocked")),
                         f(mean_of("E3b", name, c, g, "C_all_blocked", "C with the whole image blocked")),
                         f(mean_of("E3b", name, c, g, "shift", "ld_clean minus clean ld under none"))])
            cells.append([SET_LABEL[name], LABEL[c].replace("\n", " ")] + [f(mean_of("E3b cells", name, c, g, col))
                         for col in ("ld_clean", "ld_ko_evidence", "ld_kc", "ld_ko_evidence_kc", "ld_ko_all", "ld_ko_all_kc")])
    md("E3b: caption contribution per caption, present items",
       ["Set", "Caption", "Count", "C", "`ld_kc` minus clean `ld` under `none`", "Mean absolute value of that", "`interaction`",
        "C with the evidence blocked", "C with the whole image blocked", "`ld_clean` minus clean `ld` under `none`"], rows)
    md("E3b: cell means (evidence readable or blocked, caption readable or blocked)",
       ["Set", "Caption", "evidence readable, caption readable (`ld_clean`)", "evidence blocked, caption readable (`ld_ko_evidence`)",
        "evidence readable, caption blocked (`ld_kc`)", "both blocked (`ld_ko_evidence_kc`)", "image blocked, caption readable (`ld_ko_all`)",
        "image and caption blocked (`ld_ko_all_kc`)"], cells)

    rows = []
    for name in ("absent", "absent_strict"):
        d = Ab[Ab.item.isin(S[name])]
        for c in [c for c in CONDS if c != "answer"]:
            g = d[d.cond == c]
            r = [SET_LABEL[name], LABEL[c].replace("\n", " "), cnt(g), f(mean_of("E3b absent", name, c, g, "ld_clean")),
                 f(share_of("E3b absent", name, c, g, g.ld_clean > 0, "share yes, clean"), pct=True).split(" [")[0],
                 f(mean_of("E3b absent", name, c, g, "ld_ko_all")),
                 f(share_of("E3b absent", name, c, g, g.ld_ko_all > 0, "share yes, K-full(all)"), pct=True).split(" [")[0]]
            r += ["", "", "", ""] if c == "none" else [
                f(mean_of("E3b absent", name, c, g, "shift", "ld_clean minus clean ld under none")),
                f(mean_of("E3b absent", name, c, g, "C")),
                f(mean_of("E3b absent", name, c, g, "kc_minus_none", "ld_kc minus clean ld under none")),
                f(mean_of("E3b absent", name, c, g, "shift_ko_all", "ld_ko_all minus ld_ko_all under none"))]
            rows.append(r + [f(mean_of("E3b absent", name, c, g, "dj_orig")).split(" [")[0]])
    md("E3b: absent partners per caption", ["Set", "Caption", "Count", "`ld_clean`", "Share yes", "`ld_ko_all`", "Share yes, image blocked",
                                           "`ld_clean` minus clean `ld` under `none`", "C", "`ld_kc` minus clean `ld` under `none`",
                                           "`ld_ko_all` minus `ld_ko_all` under `none`", "DJ's `orig`"], rows)

    # K-cap leaves nothing of the caption but its length: equal token counts give equal scores
    gaps = []
    for kind_df in (P, Ab):
        for _, g in kind_df[kind_df.cond != "none"].groupby("item"):
            for _, h in g.groupby("n_caption_tokens"):
                if len(h) > 1:
                    gaps.append(float(h.ld_kc.max() - h.ld_kc.min()))
    md("E3b: check on K-cap", ["Check", "Value"],
       [["pairs of captions of one item with the same number of caption tokens", len(gaps)],
        ["largest difference in `ld_kc` within such a pair", f"{max(gaps):.4f}" if gaps else "n/a"],
        ["median difference", f"{np.median(gaps):.4f}" if gaps else "n/a"]])
    note("E3b check", "all rows", "captions", "largest ld_kc gap between captions of equal token count", max(gaps) if gaps else np.nan, n_rows=len(gaps))


# ---------------------------------------------------------------- validation against DJ

def validation(P, Ab, S):
    none = P[P.cond == "none"]
    rows = [["`loss_evidence` with DJ's drop", "matched, `none`", cnt(none), f(corr_of("validation", "matched", "none", none, "loss_evidence", "dj_drop"), nd=3)],
            ["`loss_evidence` with DJ's drop", "primary, `none`", cnt(none[none.item.isin(S["primary"])]),
             f(corr_of("validation", "primary", "none", none[none.item.isin(S["primary"])], "loss_evidence", "dj_drop"), nd=3)],
            ["D with DJ's net drop", "valid control set, `none`", cnt(none[none.D.notna()]), f(corr_of("validation", "valid_ctrl", "none", none, "D", "dj_net_drop"), nd=3)],
            ["`loss_ctrl1` with DJ's control drop", "items with a valid `ctrl1`, `none`", cnt(none[none.loss_ctrl1.notna()]),
             f(corr_of("validation", "valid ctrl1", "none", none, "loss_ctrl1", "dj_control_drop"), nd=3)],
            ["`drop_h` with DJ's drop (same blurred image)", "matched, `none`", cnt(none), f(corr_of("validation", "matched", "none", none, "drop_h", "dj_drop"), nd=3)],
            ["`support_all` with DJ's drop", "matched, `none`", cnt(none), f(corr_of("validation", "matched", "none", none, "support_all", "dj_drop"), nd=3)]]
    for c in CONDS:
        g = P[P.cond == c]
        rows.append([f"`ld_ko_all` with DJ's text-only score, {LABEL[c]}".replace("\n", " "), "matched present", cnt(g),
                     f(corr_of("validation", "matched", c, g, "ld_ko_all", "dj_textonly"), nd=3)])
    for c in [c for c in CONDS if c != "answer"]:
        g = Ab[Ab.item.isin(S["absent"]) & (Ab.cond == c)]
        rows.append([f"`ld_ko_all` with DJ's text-only score, {LABEL[c]}".replace("\n", " "), "absent partners", cnt(g),
                     f(corr_of("validation", "absent", c, g, "ld_ko_all", "dj_textonly"), nd=3)])
    md("Validation against DJ: Spearman over items", ["Pair", "Rows", "Count", "Spearman"], rows)

    rows = []
    for c in CONDS:
        g = P[P.cond == c]
        rows.append([LABEL[c].replace("\n", " "), f"{(g.ld_clean - g.dj_orig).abs().median():.3f}", f"{(g.ld_clean - g.dj_orig).abs().max():.3f}",
                     f"{(g.ld_blur - g.dj_erased).abs().median():.3f}", f"{(g.ld_blur - g.dj_erased).abs().max():.3f}",
                     f"{(g.ld_clean - g.dj_orig).mean():+.3f}", f"{(g.ld_blur - g.dj_erased).mean():+.3f}",
                     f"{int(((g.ld_clean > 0) != (g.dj_orig > 0)).sum())}", f"{int(((g.ld_blur > 0) != (g.dj_erased > 0)).sum())}"])
        note("validation", "matched", c, "median abs(ld_clean - dj_orig)", (g.ld_clean - g.dj_orig).abs().median(), n_rows=len(g))
        note("validation", "matched", c, "median abs(ld_blur - dj_erased)", (g.ld_blur - g.dj_erased).abs().median(), n_rows=len(g))
    md("Harness scores against DJ's on the same image, 208 matched present items (eager against `sdpa`, one prompt against batches of 8)",
       ["Caption", "Median abs. gap, original image", "Largest", "Median abs. gap, blurred image", "Largest", "Mean signed gap, original",
        "Mean signed gap, blurred", "Answers that differ, original", "Answers that differ, blurred"], rows)


# ---------------------------------------------------------------- support and veto (Rach, 14 December)

def support_veto(P, S):
    out = {}
    for name in ("matched", "primary"):
        d = P[P.item.isin(S[name])]
        rows, a, b = [], [], []
        for c in CONDS:
            g = d[d.cond == c]
            sup, veto = mean_of("support and veto", name, c, g, "support_all"), mean_of("support and veto", name, c, g, "veto_all")
            dh, dj = mean_of("support and veto", name, c, g, "drop_h"), mean_of("support and veto", name, c, g, "dj_drop")
            out[name, c] = dict(support=sup, veto=veto, drop_h=dh, dj_drop=dj)
            rows.append([LABEL[c].replace("\n", " "), cnt(g), f(sup), f(veto), f(dh), f(dj),
                         f(mean_of("support and veto", name, c, g, "drop_h_minus_dj", "drop_h minus dj_drop")),
                         f(ratio_of("support and veto", name, c, g, "support_all", "drop_h", "support_all over drop_h"), pct=True)])
            m = {col: mean_of("2x2", name, c, g, col) for col in ("ld_clean", "ld_ko_evidence", "ld_ko_allbut", "ld_ko_all", "ld_blur",
                                                                 "ld_blur_ko_evidence", "ld_blur_ko_allbut")}
            lab = LABEL[c].replace("\n", " ")
            a.append([lab, f(m["ld_clean"]), f(m["ld_ko_allbut"]), f(m["ld_ko_evidence"]), f(m["ld_ko_all"])])
            b.append([lab, f(m["ld_blur"]), f(m["ld_blur_ko_allbut"]), f(m["ld_blur_ko_evidence"]), f(m["ld_ko_all"])])
            for col, meas in (("blur_ev_minus_allbut", "ld_blur_ko_evidence minus ld_blur_ko_allbut"),
                              ("blur_minus_blur_ko_evidence", "ld_blur minus ld_blur_ko_evidence"),
                              ("blur_minus_blur_ko_allbut", "ld_blur minus ld_blur_ko_allbut")):
                out[name, c][col] = mean_of("2x2", name, c, g, col, meas)
        md(f"Support and veto per caption, {SET_LABEL[name]} ({cnt(d)})",
           ["Caption", "Count", "`support_all` = `ld_clean - ld_ko_all`", "`veto_all` = `ld_ko_all - ld_blur`", "`drop_h` = `ld_clean - ld_blur`",
            "DJ's drop", "`drop_h` minus DJ's drop", "`support_all` over `drop_h`"], rows)
        head = ["Caption", "box readable, rest readable", "box readable, rest blocked", "box blocked, rest readable", "box blocked, rest blocked"]
        md(f"2 x 2, original image, {SET_LABEL[name]}: mean score (`ld_clean`, `ld_ko_allbut`, `ld_ko_evidence`, `ld_ko_all`)", head, a)
        md(f"2 x 2, blurred image, {SET_LABEL[name]}: mean score (`ld_blur`, `ld_blur_ko_allbut`, `ld_blur_ko_evidence`, `ld_ko_all`)", head, b)
        md(f"Blurred image, {SET_LABEL[name]}: paired differences", ["Caption", "`ld_blur_ko_evidence - ld_blur_ko_allbut`",
                                                                    "`ld_blur - ld_blur_ko_evidence` (reading the blurred patch)",
                                                                    "`ld_blur - ld_blur_ko_allbut` (reading the rest)"],
           [[LABEL[c].replace("\n", " "), f(out[name, c]["blur_ev_minus_allbut"]), f(out[name, c]["blur_minus_blur_ko_evidence"]),
             f(out[name, c]["blur_minus_blur_ko_allbut"])] for c in CONDS])
    return out


# ---------------------------------------------------------------- figures

def save(fig, name, dirs):
    fig.tight_layout()
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=160, bbox_inches="tight")   # tight: the legends sit below the axes
    plt.close(fig)
    print(f"figure {name} -> " + ", ".join(str(d) for d in dirs))


def legend_below(ax, ncol=2, y=-0.16):
    ax.legend(frameon=False, fontsize=8.5, labelcolor=DJ.TEXT, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


def fig_d_by_caption(res, d, dirs):
    names = ("attention knockout: D (evidence minus control tokens)", "DJ's blur: net drop (object minus control box)")
    tab = pd.concat({names[0]: pd.DataFrame({k: [res["primary", "D"][c][0][i] for c in CONDS] for i, k in enumerate(("mean", "lo", "hi"))}, index=CONDS),
                     names[1]: pd.DataFrame({k: [res["primary", "dj_net_drop"][c][0][i] for c in CONDS] for i, k in enumerate(("mean", "lo", "hi"))}, index=CONDS)},
                    axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    DJ.dotplot(ax, tab, [(names[0], S1), (names[1], S2)], "loss in log-odds",
               f"Dependence on the object's tokens under each caption (primary set: {cnt(d)})")
    legend_below(ax, y=-0.2)
    save(fig, "fig_D_by_caption.png", dirs)


def fig_d_vs_textpred(P, S, dirs):
    d = P[P.item.isin(S["primary"])].copy()
    groups = [("no caption", ["none"], S1), ("caption that does not state the answer", ["visual", "inferable", "unrelated", "nonvisual"], S2),
              ("answer-stating or asserted caption", ["answer", "asserted"], S3)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for lab, cs, col in groups:
        g = d[d.cond.isin(cs)]
        ax.plot(g.text_pred, g.D, "o", ms=4.5, color=col, mec="white", mew=0.6, alpha=0.75, label=f"{lab} ({len(g)} item-captions)", zorder=2)
    d["q"] = pd.qcut(d.text_pred, 5, labels=False)
    xs, ms, los, his = [], [], [], []
    for q in range(5):
        g = d[d.q == q]
        m, lo, hi = A.boot_mean(g, "D")
        xs.append(g.text_pred.mean()); ms.append(m); los.append(lo); his.append(hi)
    ax.vlines(xs, los, his, color=DJ.TEXT, lw=2, zorder=3)
    ax.plot(xs, ms, "-", color=DJ.TEXT, lw=1.2, zorder=3)
    ax.plot(xs, ms, "o", ms=8, color=DJ.TEXT, mec="white", mew=2, zorder=4, label="mean of each fifth of text predictability, 95% interval")
    rho = A.spearman(d.text_pred, d.D)
    ax.set_xlabel("text predictability: log-odds with every image token blocked", color=DJ.TEXT)
    ax.set_ylabel("D: loss in log-odds", color=DJ.TEXT)
    ax.set_title(f"D against text predictability (primary set: {cnt(d)}; Spearman {rho:+.2f})", color=DJ.TEXT, loc="left", fontsize=11)
    DJ.style(ax)
    legend_below(ax, y=-0.2)
    save(fig, "fig_D_vs_textpred.png", dirs)


def fig_additivity(P, S, dirs):
    d = P[P.item.isin(S["primary"])]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for ax, c in zip(axes, ("answer", "asserted")):
        g = d[d.cond == c]
        for (lab, cols, col), dx in zip((("evidence readable", ("ld_clean", "ld_kc"), S1),
                                         ("evidence blocked (K-full on the evidence tokens)", ("ld_ko_evidence", "ld_ko_evidence_kc"), S2)), (-0.04, 0.04)):
            st = [A.boot_mean(g, k) for k in cols]
            xs = np.array([0, 1]) + dx
            ax.plot(xs, [s[0] for s in st], "-", color=col, lw=2, zorder=2)
            ax.vlines(xs, [s[1] for s in st], [s[2] for s in st], color=col, lw=2, zorder=2)
            ax.plot(xs, [s[0] for s in st], "o", ms=8, color=col, mec="white", mew=2, label=lab, zorder=3)
        inter = A.boot_mean(g, "interaction")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["caption readable", "caption blocked (K-cap)"], color=DJ.TEXT)
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(LABEL[c].replace("\n", " ") + f"\ninteraction {inter[0]:+.2f} [{inter[1]:+.2f}, {inter[2]:+.2f}]",
                     color=DJ.TEXT, loc="left", fontsize=10)
        DJ.style(ax)
    axes[0].set_ylabel("log-odds yes vs no", color=DJ.TEXT)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, labelcolor=DJ.TEXT, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    fig.suptitle(f"Evidence and caption routes, each readable or blocked (primary set: {cnt(d)})", x=0.01, ha="left", fontsize=11, color=DJ.TEXT)
    save(fig, "fig_additivity.png", dirs)


def fig_support_veto(sv, d, dirs, name="matched"):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(CONDS))
    sup = np.array([sv[name, c]["support"][0] for c in CONDS])
    veto = np.array([sv[name, c]["veto"][0] for c in CONDS])
    dh = [sv[name, c]["drop_h"] for c in CONDS]
    dj = [sv[name, c]["dj_drop"] for c in CONDS]
    w = 0.24
    # The veto bar starts where the support bar ends, so its far end is the blur drop whatever its sign.
    # It is drawn on top of the support bar when every veto is positive, and beside it otherwise.
    step = 0.26 if (veto < 0).any() else 0.0
    x0 = x - 0.12 - step / 2
    ax.bar(x0, sup, w, color=S1, edgecolor="white", linewidth=1.5, label="support = clean minus whole image blocked", zorder=2)
    ax.bar(x0 + step, veto, w, bottom=sup, color=S2, edgecolor="white", linewidth=1.5,
           label="veto = whole image blocked minus blurred object", zorder=2)
    if step:
        ax.hlines(sup, x0 - w / 2, x0 + step + w / 2, color=DJ.TEXT2, lw=0.8, zorder=3)
    xd = x0 + step + (0.0 if step else 0.24)
    ax.vlines(xd, [t[1] for t in dh], [t[2] for t in dh], color=DJ.TEXT, lw=2, zorder=4)
    ax.plot(xd, [t[0] for t in dh], "o", ms=8, color=DJ.TEXT, mec="white", mew=2, zorder=5, label="support + veto = blur drop in this harness, 95% interval")
    xj = xd + 0.16 + (0.04 if step else 0.0)
    ax.vlines(xj, [t[1] for t in dj], [t[2] for t in dj], color=DJ.TEXT2, lw=2, zorder=4)
    ax.plot(xj, [t[0] for t in dj], "D", ms=7, color="white", mec=DJ.TEXT2, mew=2, zorder=5, label="DJ's blur drop, 95% interval")
    ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in CONDS], color=DJ.TEXT)
    ax.set_ylabel("log-odds", color=DJ.TEXT)
    ax.set_title(f"The blur drop split into lost support and veto ({SET_LABEL[name]}: {cnt(d)})", color=DJ.TEXT, loc="left", fontsize=11)
    DJ.style(ax)
    legend_below(ax, y=-0.2)
    save(fig, "fig_support_veto.png", dirs)


# ---------------------------------------------------------------- the split for R2b and R5

def heads_split(P, S, path):
    prim = P[(P.cond == "none") & P.item.isin(S["primary"])].sort_values("item")
    rng = np.random.default_rng(config.SEED)
    picks = [g.item.iloc[int(rng.integers(len(g)))] for _, g in prim.groupby("lccn", sort=True)]
    pool = prim[prim.item.isin(picks)].sort_values("item").copy()
    pool["tercile"] = pd.qcut(pool.box_area, 3, labels=False)
    n_photos = len(pool)
    total = 50 if n_photos >= 50 else n_photos
    sizes = pool.tercile.value_counts().sort_index()
    quota = {int(t): total // 3 for t in sizes.index}
    for t in sorted(sizes.index, key=lambda t: (-sizes[t], t))[:total - 3 * (total // 3)]:
        quota[int(t)] += 1
    assert all(quota[int(t)] <= sizes[t] for t in sizes.index), (quota, sizes.to_dict())
    order = []
    for t in sorted(quota):
        ids = pool[pool.tercile == t].item.tolist()
        order += [ids[i] for i in rng.permutation(len(ids))[:quota[t]]]
    split = {i: ("discovery" if k % 2 == 0 else "heldout") for k, i in enumerate(order)}
    chosen = pool[pool.item.isin(order)].assign(split=lambda x: x.item.map(split))
    out = dict(
        seed=config.SEED, source="present, primary", primary_items=int(prim.item.nunique()), primary_photos=int(prim.lccn.nunique()),
        rule=("One item per photo, drawn at random. Terciles of box_area are taken over those items. "
              + ("50 items are drawn, as equal a number from each tercile as possible, " if n_photos >= 50 else
                 "The primary set has fewer than 50 photos, so every one of those items is used, ")
              + "and within each tercile they alternate between discovery and held-out."),
        tercile_edges=[float(v) for v in pool.groupby("tercile").box_area.max().tolist()[:2]],
        n_discovery=int((chosen.split == "discovery").sum()), n_heldout=int((chosen.split == "heldout").sum()),
        discovery=sorted(chosen.item[chosen.split == "discovery"]), heldout=sorted(chosen.item[chosen.split == "heldout"]),
        items=[dict(item=r.item, lccn=r.lccn, box_area=round(float(r.box_area), 4), tercile=int(r.tercile), split=r.split)
               for r in chosen.sort_values("item").itertuples()])
    assert len(set(out["discovery"]) & set(out["heldout"])) == 0 and chosen.lccn.is_unique
    assert abs(out["n_discovery"] - out["n_heldout"]) <= 1 and out["n_discovery"] + out["n_heldout"] == total
    if path is not None:
        path.write_text(json.dumps(out, indent=1) + "\n")
    md("Split for R2b and R5", ["What", "Value"],
       [["primary set", f"{out['primary_items']} items, {out['primary_photos']} photos"],
        ["items used (one per photo)", total], ["discovery", out["n_discovery"]], ["held-out", out["n_heldout"]],
        ["per tercile, discovery", ", ".join(str(int(((chosen.split == 'discovery') & (chosen.tercile == t)).sum())) for t in sorted(quota))],
        ["per tercile, held-out", ", ".join(str(int(((chosen.split == 'heldout') & (chosen.tercile == t)).sum())) for t in sorted(quota))],
        ["`box_area` tercile edges", ", ".join(f"{v:.3f}" for v in out["tercile_edges"])],
        ["mean `box_area`, discovery and held-out", f"{chosen.box_area[chosen.split == 'discovery'].mean():.3f}, {chosen.box_area[chosen.split == 'heldout'].mean():.3f}"]])
    return out


# ---------------------------------------------------------------- checks

def done_when(df, partial):
    """One row per item and available caption, and no missing value in a column that applies."""
    items = H.load_items()
    by_id = {it["id"]: it for it in items}
    matched = H.matched_items(items)
    want = {(x["id"], c) for it in matched for x in (it, by_id[H.partner_id(it["id"])]) for c in CONDS if x["captions"].get(c) is not None}
    got = set(zip(df.item, df.cond))
    assert len(df) == len(got), "duplicate rows"
    if partial:
        assert got <= want
        print(f"partial table: {len(got)} of {len(want)} rows")
        return
    assert got == want, f"{len(want - got)} rows missing, {len(got - want)} unexpected"
    p, a = df[df.kind == "present"], df[df.kind == "absent"]
    cap, acap = p[p.cond != "none"], a[a.cond != "none"]
    always = (["ld_clean", "ld_ko_evidence", "ld_ko_all", "ld_ko_allbut", "ld_kd_evidence", "ld_kd_all", "ld_blur", "ld_blur_ko_evidence",
               "ld_blur_ko_allbut", "loss_evidence", "loss_all", "loss_allbut", "loss_kd_evidence", "loss_kd_all", "text_pred", "support_all",
               "veto_all", "drop_h", "dj_orig", "dj_erased", "dj_control", "dj_drop", "dj_control_drop", "dj_net_drop", "dj_textonly", "d1",
               "n_image_tokens", "n_evidence_tokens", "box_area", "ctrl_status", "top_is_yesno_clean", "top_is_yesno_ko_all"])
    miss = p[always].isna().sum()
    assert not miss.any(), miss[miss > 0].to_dict()
    for c in ("ld_kc", "ld_ko_evidence_kc", "ld_ko_all_kc", "C", "interaction"):
        assert cap[c].notna().all() and p[p.cond == "none"][c].isna().all(), c
    for c in ("ctrl1", "ctrl2", "ctrl3"):
        assert (p[f"ld_ko_{c}"].notna() == p[f"n_{c}_tokens"].notna()).all() and (p[f"loss_{c}"].notna() == p[f"ld_ko_{c}"].notna()).all(), c
    assert (p.D.notna() == (p.n_valid_controls >= 1)).all() and (p.loss_ctrl.notna() == (p.n_valid_controls >= 1)).all()
    assert (p.relay.notna() == (p.loss_evidence > 0.5)).all()
    assert ((p.ctrl_status == "ok") == (p.n_valid_controls >= 1)).all()
    amiss = a[["ld_clean", "ld_ko_all", "loss_all", "text_pred", "dj_orig", "dj_textonly", "c1", "top_is_yesno_clean", "top_is_yesno_ko_all"]].isna().sum()
    assert not amiss.any(), amiss[amiss > 0].to_dict()
    assert acap.ld_kc.notna().all() and acap.C.notna().all()
    chk = p[p.ld_blur_ko_all.notna()]
    gap = float((chk.ld_blur_ko_all - chk.ld_ko_all).abs().max())
    assert chk.item.nunique() == 5 and len(chk) == 35 and gap < 1e-3, (chk.item.nunique(), len(chk), gap)
    md("Done-when checks on the table", ["Check", "Result"],
       [["rows", f"{len(df)}: {len(p)} present ({p.item.nunique()} items x 7 captions), {len(a)} absent ({a.item.nunique()} partners x 6 captions)"],
        ["one row per item and available caption", "yes"],
        ["missing values in a column that applies", 0],
        ["`ld_ko_ctrl1`, `ld_ko_ctrl2`, `ld_ko_ctrl3` present", ", ".join(str(int(p[f'ld_ko_{c}'].notna().sum() / 7)) for c in ("ctrl1", "ctrl2", "ctrl3")) + " items"],
        ["D defined", f"{int(p.D.notna().sum())} rows ({p[p.D.notna()].item.nunique()} items)"],
        ["`relay` defined (`loss_evidence > 0.5`)", f"{int(p.relay.notna().sum())} of {len(p)} rows"],
        ["K-full(all) on the blurred image against `ld_ko_all`", f"{chk.item.nunique()} items, {len(chk)} rows, largest gap {gap:.6f}"],
        ["top token not yes or no, clean", f"{int((~df.top_is_yesno_clean).sum())} of {len(df)}"],
        ["top token not yes or no, K-full(all)", f"{int((~df.top_is_yesno_ko_all).sum())} of {len(df)}"]])
    # the same harness measured E0 on 13 December; the means must agree
    e0 = json.loads((H.REPORT / "e0.json").read_text())
    for c in ("none", "answer", "asserted"):
        g = p[p.cond == c]
        for col in ("ld_clean", "ld_ko_all"):
            assert abs(g[col].mean() - e0[c]["present"][col]["mean"]) < 2e-3, (c, col, g[col].mean(), e0[c]["present"][col]["mean"])
    print("E0 cross-check: mean ld_clean and ld_ko_all under none, answer and asserted equal e0.json within 0.002")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="test on an unfinished table; writes only to logs/r2_partial/")
    args = ap.parse_args()
    print(f"free space for results: {H.require_free_space():.1f} GB")
    stored = pd.read_parquet(TABLE)
    raw = stored[[c for c in stored.columns if c not in ADDED]]
    df = build(raw)
    done_when(df, args.partial)
    if args.partial:
        n = df.groupby("item").size()
        pres_done = {i for i in n.index if i.endswith("_P") and n[i] == 7 and n.get(H.partner_id(i), 0) == 6}
        df = df[df.item.isin(pres_done | {H.partner_id(i) for i in pres_done})]
        dirs = [REPO / "logs" / "r2_partial"]      # git-ignored: a test leaves the report folder alone
    else:
        H.require_free_space()
        tmp = TABLE.with_name(TABLE.name + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, TABLE)
        print(f"wrote {TABLE}: {len(df)} rows, {len(df.columns)} columns")
        dirs = list(dict.fromkeys([H.FIGS, H.REPORT]))

    dfh = with_helpers(df)
    P, Ab = dfh[dfh.kind == "present"], dfh[dfh.kind == "absent"]
    S = make_sets(dfh)
    e1(P, S)
    res = e2(P, S)
    e3(P, S)
    e3b(P, Ab, S)
    validation(P, Ab, S)
    sv = support_veto(P, S)

    prim = P[P.item.isin(S["primary"])]
    fig_d_by_caption(res, prim[prim.cond == "none"], dirs)
    fig_d_vs_textpred(P, S, dirs)
    fig_additivity(P, S, dirs)
    fig_support_veto(sv, P[P.cond == "none"], dirs)
    split = heads_split(P, S, None if args.partial else REPO / "internals" / "heads_split.json")

    # gate values (brief R2, with Rach's change of 14 December)
    none = P[P.cond == "none"]
    rows, gate = [], {}
    for name in ("primary", "present_all", "valid_ctrl"):
        d = none[none.item.isin(S[name])]
        gate[name] = mean_of("gate", name, "none", d, "D")
        rows.append([f"D under `none`, {SET_LABEL[name]} ({cnt(d)})", f(gate[name])])
    for name in ("primary", "present_all", "matched"):
        d = P[P.item.isin(S[name]) & (P.cond == "asserted")]
        rows.append([f"mean C under `asserted`, {SET_LABEL[name]}", f(mean_of("gate", name, "asserted", d, "C"))])
    for name in ("absent", "absent_strict"):
        d = Ab[Ab.item.isin(S[name]) & (Ab.cond == "asserted")]
        rows.append([f"mean C under `asserted`, {SET_LABEL[name]} ({cnt(d)})", f(mean_of("gate", name, "asserted", d, "C"))])
    for name in ("primary", "present_all", "valid_ctrl", "matched"):
        d = none[none.item.isin(S[name])]
        rows.append([f"mean `loss_evidence` over mean DJ's drop, `none`, {SET_LABEL[name]}",
                     f(ratio_of("gate", name, "none", d, "loss_evidence", "dj_drop", "mean loss_evidence over mean dj_drop"), pct=True)])
        rows.append([f"mean `loss_evidence` over mean `support_all`, `none`, {SET_LABEL[name]}",
                     f(ratio_of("gate", name, "none", d, "loss_evidence", "support_all", "mean loss_evidence over mean support_all"), pct=True)])
    md("Gate values", ["Value", "Result"], rows)

    out = pd.DataFrame(SUMMARY)
    target = dirs[-1] / "knockout_summary.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False, float_format="%.4f")
    print(f"wrote {target}: {len(out)} rows")
    print(f"free space for results: {H.free_gb():.1f} GB")

    if not args.partial:
        assert len(split["discovery"]) + len(split["heldout"]) >= 2
        for name in ("primary", "present_all", "valid_ctrl"):
            print(f"gate, D under none, {name}: {gate[name][0]:+.3f} [{gate[name][1]:+.3f}, {gate[name][2]:+.3f}]")
        assert gate["primary"][1] > 0, "GATE: the interval of D under none includes 0 on the primary set. Stop and report; the next step is R4."
        print("gate passed: the interval of D under none excludes 0 on the primary set")
        print("R2 ANALYSIS OK")


if __name__ == "__main__":
    main()
