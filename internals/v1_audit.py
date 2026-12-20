"""The FSA audit: reads the annotators' filled-in sheets and makes the three sets of items: not_contradicted, verified
and strict. v1_fsa_tables.py and v1_analyze.py both use this, so that their sets are the same. No torch.

The rules were fixed in internals/predictions.md before any sheet was filled in. Addendum of 17 December 2026:

  present item   verified: x_visible = yes (page 1) and box_on_x = yes (page 2); strict: all_instances_boxed = yes too
  absent item    verified: x_visible = no (page 1); the strict set has the same absent items
  unclear or empty means not verified
  the first annotator's answers are the labels; an item that the second annotator has too is in neither set
  when any answer of the two differs, on either page

Addendum of 20 December 2026, which also says on page 1 what yes, unclear and no mean:

  present item   not_contradicted: x_visible = yes or unclear and box_on_x = yes
  absent item    not_contradicted: x_visible = no or unclear
  an empty answer keeps an item out
  an item that the second annotator has too must meet the rule on both annotators' sheets; the answers need not be the same

The sheets are the ones of v1_audit_pack.py. They are joined to the items by row number, through
internals/audit/fsa_audit_key.tsv.
"""
import csv
import io
from pathlib import Path

import numpy as np

KEY = Path(__file__).resolve().parent / "audit" / "fsa_audit_key.tsv"
PAGE1, PAGE2 = ("x_visible",), ("box_on_x", "all_instances_boxed", "controls_clean")
QUESTIONS = PAGE1 + PAGE2


def add_arguments(ap):
    ap.add_argument("--audit", type=Path, nargs=2, metavar=("PAGE1", "PAGE2"), help="the first annotator's two sheets, all 78 photos")
    ap.add_argument("--audit2", type=Path, nargs=2, metavar=("PAGE1", "PAGE2"), help="the second annotator's two sheets, 26 photos")


# ---------------------------------------------------------------- reading

def read_sheet(path):
    """The rows of a filled-in sheet. A spreadsheet program may save it with commas or semicolons, or as UTF-16."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    sep = max("\t,;", key=(text.splitlines() or [""])[0].count)
    rows = csv.DictReader(io.StringIO(text, newline=""), delimiter=sep)
    return [{c: (v or "").strip() for c, v in r.items() if c} for r in rows if (r.get("row") or "").strip()]


def read_key():
    with open(KEY) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_audit(page1, page2):
    """One annotator's two sheets: {item: {question: answer, kind, photo}}. Page 2 answers are "" for absent items.
    Rows with an empty answer are printed, because such an item does not count as verified."""
    key = read_key()
    out, photos = {}, None
    for path, row, cols in ((page1, "row_p1", PAGE1), (page2, "row_p2", PAGE2)):
        by_row, rows = {k[row]: k for k in key if k[row]}, read_sheet(path)
        lacks = [c for c in ("photo", "x", *cols) if not rows or c not in rows[0]]
        assert not lacks, (f"{path} has no column {', '.join(lacks)}: give the page 1 sheet, then the page 2 sheet"
                           + (" (box_on_x came with the pack of 17 December: an older page 2 sheet cannot be used)" if lacks == ["box_on_x"] else ""))
        done, empty = {}, []
        for r in rows:
            k = by_row.get(r["row"])
            assert k and (r["photo"], r["x"]) == (k["photo"], k["x"]), f"row {r['row']} of {path} does not match the key"
            assert k["item"] not in done, f"row {r['row']} is in {path} twice"
            asked = [c for c in cols if c != "controls_clean" or k["blue_boxes"] != "0"]      # without blue boxes it is not asked, so that cell is not read
            vals = {c: r[c].lower() for c in asked}
            bad = {c: v for c, v in vals.items() if v not in ("", "yes", "no", "unclear")}
            assert not bad, f"row {r['row']} of {path}: allowed values are yes, no, unclear; got {bad}"
            if not all(vals.values()):
                empty.append(r["row"])
            done[k["item"]] = dict(vals, kind=k["kind"], photo=k["photo"])
        photos = photos or {r["photo"] for r in rows}            # page 2 must cover the photos of page 1
        want = {k["item"] for k in key if k[row] and k["photo"] in photos}
        assert set(done) == want, f"{path}: {len(want - set(done))} rows are missing and {len(set(done) - want)} are from photos that the page 1 sheet does not have"
        print(f"{path}: {len(done)} rows on {len(photos)} photos, {len(empty)} with an empty answer" + (f" (rows {', '.join(empty)})" if empty else ""))
        for i, vals in done.items():
            out.setdefault(i, dict.fromkeys(QUESTIONS, "")).update(vals)
    return out


# ---------------------------------------------------------------- the sets and the agreement

def kappa(a, b):
    """(share of equal labels, Cohen's kappa) of two lists of labels; None for kappa when both raters use one label only."""
    labels = sorted(set(a) | set(b))
    m = np.array([[sum(x == i and y == j for x, y in zip(a, b)) for j in labels] for i in labels], dtype=float)
    po, pe = np.trace(m) / m.sum(), float((m.sum(0) * m.sum(1)).sum()) / m.sum() ** 2
    return (po, (po - pe) / (1 - pe)) if pe < 1 else (po, None)


def meets(sheets):
    """The items that meet the rule of not_contradicted on one annotator's sheets. An empty answer is neither yes nor unclear."""
    return {i for i, r in sheets.items()
            if (r["x_visible"] in ("no", "unclear") if r["kind"] == "absent" else r["x_visible"] in ("yes", "unclear") and r["box_on_x"] == "yes")}


class Audit:
    """steps: [(what, items left)], from every item down to the strict set; each step keeps a part of the one before.
    sets: {"not_contradicted": items, "verified": items, "strict": items}, each inside the one before.
    Present and absent items are together in each."""

    def __init__(self, first, second=None):
        self.first, self.second = first, second
        self.differ = {q: {i for i in second if first[i][q] != second[i][q]} for q in QUESTIONS} if second else {}
        apart = set().union(*self.differ.values())
        absent = {i for i in first if first[i]["kind"] == "absent"}
        says = lambda q, v: {i for i in first if first[i][q] == v}  # noqa: E731
        seen = (says("x_visible", "yes") - absent) | (says("x_visible", "no") & absent)
        boxed = seen & (says("box_on_x", "yes") | absent)
        verified = boxed - apart
        strict = verified & (says("all_instances_boxed", "yes") | absent)
        # 20 December: unclear on page 1 does not speak against the label. The two sets above are made as before.
        open_x = seen | says("x_visible", "unclear")
        open_box = open_x & (says("box_on_x", "yes") | absent)
        assert open_box == meets(first)
        loose = open_box - (set(second) - meets(second)) if second else open_box
        self.steps = [("in the audit", set(first)), ("`x_visible` is yes or unclear (present), no or unclear (absent)", open_x), ("and `box_on_x` is yes (present)", open_box),
                      ("and both are so on the second annotator's sheets: `not_contradicted`", loose), ("and `x_visible` is yes (present) or no (absent)", loose & seen),
                      ("and no answer differs between the annotators: `verified`", verified), ("and `all_instances_boxed` is yes (present): `strict`", strict)]
        assert all(b <= a for (_, a), (_, b) in zip(self.steps, self.steps[1:])) and (loose & seen) - apart == verified, "a step is larger than the one before it"
        self.sets = dict(not_contradicted=loose, verified=verified, strict=strict)

    def flow(self):
        """One dict per step and kind: the items left and their photos."""
        out = []
        for what, items in self.steps:
            for kind in ("present", "absent"):
                k = [i for i in items if self.first[i]["kind"] == kind]
                out.append(dict(step=what, kind=kind, n_items=len(k), n_images=len({self.first[i]["photo"] for i in k})))
        return out

    def flow_rows(self):
        f = self.flow()
        return [[p["step"]] + [f"{x['n_items']}, {x['n_images']}" for x in (p, a)] for p, a in zip(f[::2], f[1::2])]

    def agreement(self):
        """One dict per question: the items both annotators answered, the share with the same answer, Cohen's kappa
        (None if both used one label only, or none), and the number of items with different answers."""
        out = []
        for q in QUESTIONS if self.second else ():
            both = [i for i in self.second if self.first[i][q] and self.second[i][q]]
            same, k = kappa([self.first[i][q] for i in both], [self.second[i][q] for i in both]) if both else (None, None)
            out.append(dict(question=q, page=1 if q in PAGE1 else 2, n_items=len(both), n_images=len({self.first[i]["photo"] for i in both}),
                            same=same, kappa=k, n_differ=len(self.differ[q])))
        return out

    def agreement_rows(self):
        return [[f"`{a['question']}`", a["page"], f"{a['n_items']}, {a['n_images']}", "n/a" if a["same"] is None else f"{100 * a['same']:.1f}%",
                 "n/a" if not a["n_items"] else "n/a (one label only)" if a["kappa"] is None else f"{a['kappa']:.2f}", a["n_differ"]] for a in self.agreement()]


FLOW_HEAD = ["Step", "Present items, photos", "Absent items, photos"]
AGREEMENT_COLS = ["question", "page", "n_items", "n_images", "same", "kappa", "n_differ"]
AGREEMENT_HEAD = ["Question", "Page", "Items both answered, photos", "Same answer", "Cohen's kappa", "Items with different answers"]


def load(args):
    """The Audit of the command line, or None without --audit."""
    if not args.audit:
        assert not args.audit2, "--audit2 needs --audit"
        return None
    first = read_audit(*args.audit)
    assert len(first) == len(read_key()), f"--audit takes the first annotator's sheets, with every photo; these have {len(first)} items. The second annotator's go to --audit2"
    return Audit(first, read_audit(*args.audit2) if args.audit2 else None)
