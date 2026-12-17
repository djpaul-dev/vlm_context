"""V1 Stage 1: tables T0 to T6 for the FSA items, from the finished R2 table. CPU only, no model.

Reads internals/results/knockout.parquet (R2) and DJ's scores with no image in the prompt (textonly.jsonl)
and with a blank grey image (globalblur.jsonl, gblur5: `none` and `asserted` only), as r1_e0.py reads them.
Prints the check values of section 1 of internals/V1_BRIEF.md and asserts that each is reproduced: means
within 0.01, interval ends within 0.15, shares within 0.1 points.

    sbatch internals/slurm/cpu_py.sh internals/scripts/v1_fsa_tables.py
    ... v1_fsa_tables.py --audit internals/audit/fsa_audit_p1.tsv internals/audit/fsa_audit_p2.tsv \
                         [--audit2 internals/audit/fsa_audit_p1_dj.tsv internals/audit/fsa_audit_p2_dj.tsv]

--audit takes the first annotator's two sheets, page 1 (x_visible) and then page 2 (the box checks), as
v1_audit_pack.py made them, and joins them through fsa_audit_key.tsv. Every table is computed again on
verified items only (present: x_visible = yes and all_instances_boxed = yes; absent: x_visible = no).
--audit2 takes the second annotator's two sheets: Cohen's kappa is printed per column over the rows both answer.

Output: internals/report/v1/tables/fsa_r2.csv (long: one row per number, with set, items and images) and
internals/report/v1/fsa_r2_tables.md; with --audit the names end in _audited.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import base as B  # noqa: E402
import v1_tables as T  # noqa: E402

OUT = B.REPORT / "v1"
KEY = REPO / "internals" / "audit" / "fsa_audit_key.tsv"
COLS = ("x_visible", "all_instances_boxed", "controls_clean")
C1_GROUPS = ("unchecked", "absent", "ambiguous", "present")


def load_table():
    df = pd.read_parquet(B.RESULTS / "knockout.parquet")
    assert len(df) == 2704 and df.item.nunique() == 416
    text, grey = B.dj_rows("textonly.jsonl"), B.dj_rows("globalblur.jsonl")
    key = df.item + "|" + df.cond
    df["ld_textonly"] = [text[f"{k}|text"]["logodds"] for k in key]
    df["ld_greyimg"] = [grey[f"{k}|gblur5"]["logodds"] if f"{k}|gblur5" in grey else np.nan for k in key]
    return T.derive(df)


def read_sheet(path):
    """The rows of a filled-in sheet. A spreadsheet program may save it with commas or semicolons, or as UTF-16."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    sep = max("\t,;", key=(text.splitlines() or [""])[0].count)
    rows = csv.DictReader(io.StringIO(text, newline=""), delimiter=sep)
    return [{c: (v or "").strip() for c, v in r.items() if c} for r in rows if (r.get("row") or "").strip()]


def read_audit(page1, page2):
    """One annotator's two sheets, joined to the key by row number: {item: {column: value}}. An item with an
    empty answer does not count as verified, so the rows with one are printed."""
    key = list(csv.DictReader(open(KEY), delimiter="\t"))
    out, photos = {}, None
    for path, row, cols in ((page1, "row_p1", COLS[:1]), (page2, "row_p2", COLS[1:])):
        by_row, rows = {k[row]: k for k in key if k[row]}, read_sheet(path)
        assert rows and {"photo", "x", *cols} <= set(rows[0]), f"{path} has no column {' or '.join(cols)}: give the page 1 sheet, then the page 2 sheet"
        done, empty = {}, []
        for r in rows:
            k = by_row.get(r["row"])
            assert k and (r["photo"], r["x"]) == (k["photo"], k["x"]), f"row {r['row']} of {path} does not match the key"
            assert k["item"] not in done, f"row {r['row']} is in {path} twice"
            vals = {c: r[c].lower() for c in cols}
            bad = {c: v for c, v in vals.items() if v not in ("", "yes", "no", "unclear")}
            assert not bad, f"row {r['row']} of {path}: allowed values are yes, no, unclear; got {bad}"
            if any(not v and not (c == "controls_clean" and k["blue_boxes"] == "0") for c, v in vals.items()):
                empty.append(r["row"])
            done[k["item"]] = dict(vals, kind=k["kind"])
        photos = photos or {r["photo"] for r in rows}            # page 2 must cover the photos of page 1
        want = {k["item"] for k in key if k[row] and k["photo"] in photos}
        assert set(done) == want, f"{path}: {len(want - set(done))} rows are missing and {len(set(done) - want)} are from photos that the page 1 sheet does not have"
        print(f"{path}: {len(done)} rows on {len(photos)} photos, {len(empty)} with an empty answer" + (f" (rows {', '.join(empty)})" if empty else ""))
        for i, vals in done.items():
            out.setdefault(i, dict.fromkeys(COLS, "")).update(vals)
    return out


def kappa(a, b):
    """Cohen's kappa of two lists of labels; None when both raters use one label only."""
    labels = sorted(set(a) | set(b))
    m = np.array([[sum(x == i and y == j for x, y in zip(a, b)) for j in labels] for i in labels], dtype=float)
    po, pe = np.trace(m) / m.sum(), float((m.sum(0) * m.sum(1)).sum()) / m.sum() ** 2
    return (po, (po - pe) / (1 - pe)) if pe < 1 else (po, None)


def verified(aud):
    ok_p = {i for i, r in aud.items() if r["kind"] == "present" and r["x_visible"] == "yes" and r["all_instances_boxed"] == "yes"}
    ok_a = {i for i, r in aud.items() if r["kind"] == "absent" and r["x_visible"] == "no"}
    return ok_p, ok_a


def flow(df, present, aud):
    """T0: the count after every rule and filter."""
    items = B.load_items()
    boxed = [i for i in items if i["kind"] == "present" and i["boxes"]]
    P, N = df[(df.kind == "present") & (df.cond == "none")], df[(df.kind == "absent") & (df.cond == "none")]
    n = lambda d: (d.item.nunique(), d.lccn.nunique())  # noqa: E731
    rows = [("present items in items.jsonl", sum(i["kind"] == "present" for i in items), len({i["lccn"] for i in items if i["kind"] == "present"})),
            ("with boxes", len(boxed), len({i["lccn"] for i in boxed})),
            ("with every caption: the matched items, R2's table", 208, 78)]
    if aud is not None:
        rows.append(("verified by the audit: X visible and every X boxed", *n(P)))
    rows += [("set `all`", *n(P[P.item.isin(present["all"])])),
             ("set `yes`: says yes with no caption", *n(P[P.item.isin(present["yes"])])),
             ("set `main`: and at least two valid control sets", *n(P[P.item.isin(present["main"])])),
             ("absent partners" + (", verified absent by the audit" if aud is not None else ""), *n(N)),
             ("absent partners used in T6" + ("" if aud is not None else ": `c1` is not present"), *n(N if aud is not None else N[N.c1 != "present"]))]
    return pd.DataFrame(rows, columns=["step", "n_items", "n_images"])


def check_values(df, res):
    """Section 1 of the brief. Each line: what, got, expected."""
    P, N = df[df.kind == "present"], df[df.kind == "absent"]
    none = P[P.cond == "none"]
    yes, ctrl = none.ld_clean > 0, none.n_valid_controls >= 1
    prim = none[yes & ctrl & (none.d1 != "yes")]
    checks, o = [], T.Out()

    def count(what, got, want):
        checks.append((what, str(got), str(want), got == want))

    def num(what, r, want, pct=False):
        v, w = [x * 100 for x in r] if pct else r, want
        tol = [0.1, 0.15, 0.15] if pct else [0.01, 0.15, 0.15]
        ok = all(abs(a - b) <= t + 5e-3 + 1e-9 for a, b, t in zip(v, w, tol))    # 5e-3: the brief's values are rounded to 2 decimals
        show = lambda x: " ".join(f"{a:+.2f}" for a in x[:len(w)])  # noqa: E731
        checks.append((what, show(v), show(w), ok))

    count("items; say yes; valid control; both; after dropping d1 = yes; photos",
          (len(none), int(yes.sum()), int(ctrl.sum()), int((yes & ctrl).sum()), len(prim), prim.lccn.nunique()), (208, 170, 162, 131, 88, 55))
    count("d1 in the 88: unchecked, no, unclear", tuple(int((prim.d1 == k).sum()) for k in ("unchecked", "no", "unclear")), (70, 12, 6))
    count("c1 of the 208 partners: unchecked, ambiguous, absent, present",
          tuple(int((N[N.cond == "none"].c1 == k).sum()) for k in ("unchecked", "ambiguous", "absent", "present")), (145, 28, 25, 10))
    a = P[P.cond == "answer"]
    num("answer, all 208: region block", o.mean("", "", "", a, "R1"), (4.05, 3.27, 4.85))
    num("answer, all 208: whole-image block", o.mean("", "", "", a, "W"), (1.89, 0.77, 3.15))
    num("answer, all 208: region minus whole image", o.mean("", "", "", a.assign(_x=a.R1 - a.W), "_x"), (2.16, 0.78, 3.44))
    for c, n, ms in (("none", 170, (("region", 27.1), ("whole", 50.6))), ("answer", 194, (("region", 8.8), ("control set 1", 0.0), ("controls, their mean score", 0.0), ("whole", 1.0)))):
        g = P[(P.cond == c) & (P.ld_clean > 0)]
        count(f"{c}: items that say yes", len(g), n)
        mc = g[[f"ld_ko_{k}" for k in T.CTRL]].mean(axis=1).dropna()      # the brief does not say how it counts a control flip: both readings give its 0.0%
        col = {"region": (g.ld_ko_evidence < 0).mean(), "whole": (g.ld_ko_all < 0).mean(),
               "control set 1": (g.ld_ko_ctrl1.dropna() < 0).mean(), "controls, their mean score": (mc < 0).mean()}
        for m, want in ms:
            num(f"{c}: flips from the {m}, percent", (col[m],), (want,), pct=True)
    for cell, want in (("all visible", 5.06), ("region only", 5.63), ("rest only", 6.48), ("nothing visible", 12.48)):
        num(f"push of answer, {cell}", (a[f"push {cell}"].mean(),), (want,))
    s = P[P.cond == "asserted"]
    for cell, want in (("ld_clean", 13.52), ("ld_ko_all", 10.83), ("ld_textonly", 18.06), ("ld_greyimg", -8.98)):
        num(f"asserted, present: mean {cell}", (s[cell].mean(),), (want,))
    k = N[(N.cond == "asserted") & (N.c1 != "present")]
    count("absent partners whose c1 is not present", len(k), 198)
    num("absent, asserted: push with the image", (k["push all visible"].mean(),), (5.17,))
    num("absent, asserted: push with the image blocked", (k["push nothing visible"].mean(),), (11.48,))
    u = N[N.c1 == "unchecked"]
    count("the 145 unchecked: percent yes under none and under asserted, with the image",
          tuple(int(round(100 * (u[u.cond == c].ld_clean > 0).mean())) for c in ("none", "asserted")), (0, 1))
    print("\n#### Check values of section 1\n\n| Value | Computed | Brief | Match |\n|---|---|---|---|")
    for what, got, want, ok in checks:
        print(f"| {what} | {got} | {want} | {'yes' if ok else 'NO'} |")
    a1 = a[a.ld_clean > 0]
    print(f"\nNot a check: T2 counts each valid control set of an item (predictions.md, version 5). Under `answer` that gives {100 * a1.flip_ctrl.mean():.2f}% "
          f"of {int(a1.flip_ctrl.notna().sum())} items, from {int((a1[[f'ld_ko_{k}' for k in T.CTRL]] < 0).to_numpy().sum())} control set(s).")
    bad = [c[0] for c in checks if not c[3]]
    assert not bad, f"not reproduced: {bad}"
    print(f"\nall {len(checks)} check values reproduced")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=Path, nargs=2, metavar=("PAGE1", "PAGE2"), help="the first annotator's two sheets")
    ap.add_argument("--audit2", type=Path, nargs=2, metavar=("PAGE1", "PAGE2"), help="the second annotator's two sheets")
    args = ap.parse_args()
    B.require_free_space()
    df = load_table()
    aud, tail, label = None, "", "FSA, model-made labels, exploratory"
    if args.audit:
        aud, tail, label = read_audit(*args.audit), "_audited", "FSA, items verified by hand"
        if args.audit2:
            other = read_audit(*args.audit2)
            print("\n#### Agreement of the two annotators\n\n| Column | Rows both answered | Agreement | Cohen's kappa |\n|---|---|---|---|")
            for c in COLS:
                both = [i for i in aud if i in other and aud[i][c] and other[i][c]]
                if both:
                    po, k = kappa([aud[i][c] for i in both], [other[i][c] for i in both])
                    print(f"| `{c}` | {len(both)} | {100 * po:.1f}% | {'n/a (one label)' if k is None else f'{k:.2f}'} |")
                else:
                    print(f"| `{c}` | 0 | n/a | n/a |")
        ok_p, ok_a = verified(aud)
        df = df[df.item.isin(ok_p | ok_a)]
        assert len(ok_p) > 0, "no present item is verified in these sheets"
    o = T.Out(dataset="fsa", source="R2 table", model="qwen3-vl-4b")
    drop_present = None if aud is not None else (lambda n: n[n.c1 != "present"])
    present, _ = T.core_tables(o, df, "c1", C1_GROUPS[:3] if aud is None else C1_GROUPS, extra_absent=drop_present)
    res, t0 = o.frame(), flow(df, present, aud)
    if aud is None:
        check_values(df, res)

    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "tables" / f"fsa_r2{tail}.csv", index=False, float_format="%.5f")
    t0.to_csv(OUT / "tables" / f"fsa_r2_T0{tail}.csv", index=False)
    parts = [f"# T0 to T6 for the FSA items, from R2's table ({label})", "",
             "- Source: `internals/results/knockout.parquet` and DJ's published scores for no image in the prompt and for a blank grey image "
             "(`none` and `asserted` only). Script: `internals/scripts/v1_fsa_tables.py`.",
             "- `all`: every present item. `main`: says yes with no caption and has at least two valid control sets.",
             "- T2, control: the share of an item's valid control sets that turn its yes into a no, averaged over the items that have one.",
             "- Intervals: bootstrap over photos, 10,000 resamples, 95% percentile. Differences and ratios are paired within item.",
             "- T3 with grown sets, the relay block of T7, the region-fill edit and the captions `negated` and `mention` need Stage 5 and are not here.", "",
             T.md("T0. Item flow", ["Step", "Items", "Photos"], t0.values.tolist())]
    for s in ("all", "main"):
        parts += [f"## Set `{s}`", "", T.core_markdown(res[res.table != "T7"], s, f"{label}, set `{s}`", C1_GROUPS[:3] if aud is None else C1_GROUPS)]
    (OUT / f"fsa_r2_tables{tail}.md").write_text("\n".join(parts).rstrip() + "\n")
    print(f"\nwrote {len(res)} numbers to {OUT / 'tables' / f'fsa_r2{tail}.csv'} and {OUT / f'fsa_r2_tables{tail}.md'}")
    print("FSA TABLES OK")


if __name__ == "__main__":
    main()
