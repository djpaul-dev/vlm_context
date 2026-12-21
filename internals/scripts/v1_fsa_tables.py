"""V1 Stage 1: tables T0 to T6 for the FSA items, from the finished R2 table. CPU only, no model.

Reads internals/results/knockout.parquet (R2) and DJ's scores with no image in the prompt (textonly.jsonl)
and with a blank grey image (globalblur.jsonl, gblur5: `none` and `asserted` only), as r1_e0.py reads them.
Prints the check values of section 1 of internals/V1_BRIEF.md and asserts that each is reproduced: means
within 0.01, interval ends within 0.15, shares within 0.1 points.

    sbatch internals/slurm/cpu_py.sh internals/scripts/v1_fsa_tables.py
    ... v1_fsa_tables.py --audit internals/audit/fsa_audit_p1.tsv internals/audit/fsa_audit_p2.tsv \
                         [--audit2 internals/audit/fsa_audit_p1_dj.tsv internals/audit/fsa_audit_p2_dj.tsv]

--audit takes the first annotator's two sheets, page 1 (x_visible) and then page 2 (the box checks), as
v1_audit_pack.py made them; --audit2 the second annotator's. Every table is then made three times, on the sets
not_contradicted, verified and strict of internals/v1_audit.py, and Cohen's kappa is printed for each question.

Output: internals/report/v1/tables/fsa_r2.csv (long: one row per number, with set, items and images) and
internals/report/v1/fsa_r2_tables.md. With --audit the names end in _not_contradicted, _verified and _strict, and these
files stay as they are.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import base as B  # noqa: E402
import v1_audit as AU  # noqa: E402
import v1_tables as T  # noqa: E402

OUT = B.REPORT / "v1"
C1_GROUPS = ("unchecked", "absent", "ambiguous", "present")


def load_table():
    df = pd.read_parquet(B.RESULTS / "knockout.parquet")
    assert len(df) == 2704 and df.item.nunique() == 416
    text, grey = B.dj_rows("textonly.jsonl"), B.dj_rows("globalblur.jsonl")
    key = df.item + "|" + df.cond
    df["ld_textonly"] = [text[f"{k}|text"]["logodds"] for k in key]
    df["ld_greyimg"] = [grey[f"{k}|gblur5"]["logodds"] if f"{k}|gblur5" in grey else np.nan for k in key]
    return T.derive(df)


def flow(df, present, audited):
    """T0: the count after every rule and filter. audited: None or the name of a set of the audit."""
    items = B.load_items()
    boxed = [i for i in items if i["kind"] == "present" and i["boxes"]]
    P, N = df[(df.kind == "present") & (df.cond == "none")], df[(df.kind == "absent") & (df.cond == "none")]
    n = lambda d: (d.item.nunique(), d.lccn.nunique())  # noqa: E731
    rows = [("present items in items.jsonl", sum(i["kind"] == "present" for i in items), len({i["lccn"] for i in items if i["kind"] == "present"})),
            ("with boxes", len(boxed), len({i["lccn"] for i in boxed})),
            ("with every caption: the matched items, R2's table", 208, 78)]
    if audited:
        rows.append((f"{audited}, by the audit", *n(P)))
    rows += [("set `all`", *n(P[P.item.isin(present["all"])])),
             ("set `yes`: says yes with no caption", *n(P[P.item.isin(present["yes"])])),
             ("set `main`: and at least two valid control sets", *n(P[P.item.isin(present["main"])])),
             ("absent partners" + (f", {'not contradicted' if audited == 'not_contradicted' else 'verified'} by the audit" if audited else ""), *n(N)),
             ("absent partners used in T6" + ("" if audited else ": `c1` is not present"), *n(N if audited else N[N.c1 != "present"]))]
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


def make(df, audited=None):
    """The tables of one set of items: every item, or one of the three sets of the audit."""
    tail, label = (f"_{audited}", f"FSA, {audited} set of the audit") if audited else ("", "FSA, model-made labels, exploratory")
    groups = C1_GROUPS if audited else C1_GROUPS[:3]
    o = T.Out(dataset="fsa", source="R2 table", model="qwen3-vl-4b")
    # on every item, partners that DJ's check found present are left out of T6; on an audited set the audit decides, and pairs stay whole
    present, _ = T.core_tables(o, df, "c1", groups, extra_absent=None if audited else (lambda n: n[n.c1 != "present"]), pairs=bool(audited))
    res, t0 = o.frame(), flow(df, present, audited)
    if not audited:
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
             "- T3 with grown sets, the relay block of T7, the region-fill edit and the captions `negated` and `mention` need Stage 5 and are not here."]
    if audited:
        parts += [f"- Only items of the audit's set `{audited}`. The rules are in the addenda of 17 and 20 December 2026 in `internals/predictions.md`. In T6, present minus absent uses the pairs of which both items are in the set."]
    parts += ["", T.md("T0. Item flow", ["Step", "Items", "Photos"], t0.values.tolist())]
    for s in ("all", "main"):
        parts += [f"## Set `{s}`", "", T.core_markdown(res[res.table != "T7"], s, f"{label}, set `{s}`", groups)]
    (OUT / f"fsa_r2_tables{tail}.md").write_text("\n".join(parts).rstrip() + "\n")
    print(f"\nwrote {len(res)} numbers to {OUT / 'tables' / f'fsa_r2{tail}.csv'} and {OUT / f'fsa_r2_tables{tail}.md'}")


def main():
    ap = argparse.ArgumentParser()
    AU.add_arguments(ap)
    args = ap.parse_args()
    B.require_free_space()
    aud = AU.load(args)
    df = load_table()
    if aud is None:
        make(df)
    else:
        print("\n" + T.md("The audited sets", AU.FLOW_HEAD, aud.flow_rows()))
        print(T.md("Agreement of the two annotators", AU.AGREEMENT_HEAD, aud.agreement_rows()) or "Agreement: no second annotator's sheets were given (--audit2), so no item is left out for a disagreement.")
        for name, items in aud.sets.items():
            d = df[df.item.isin(items)]
            if (d.kind == "present").any():
                make(d, name)
            else:
                print(f"\nno present item is in the {name} set, so there are no tables for it")
    print("FSA TABLES OK")


if __name__ == "__main__":
    main()
