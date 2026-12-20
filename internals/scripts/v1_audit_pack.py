"""V1 Stage 1: the audit pack for the 208 matched FSA items and their 208 absent partners. CPU only.

Two pages since 17 December (Rach). In the first pack the sheet had a `kind` column and only the present
questions came with a boxed picture, so both gave away the expected answer to x_visible.

Page 1 asks x_visible for all 416 items, grouped by photo, with the plain photo only. Photos and questions are
shuffled (seed 0). page1() and the page 1 sheet are given the row number, the photo and X and nothing else, so
only the words of X can differ between a present and an absent row.
Page 2 asks the three box checks for the 208 items that have boxes: X's boxes in red, the control boxes in dashed
blue. It shows which items are present, so it opens on a note to finish and save page 1 first, and it has its
own row numbers and its own picture folder. Its first check, box_on_x, decides together with x_visible which present
items count as verified (internals/predictions.md, addendum of 17 December).

Wording of 20 December (Rach, second addendum in internals/predictions.md): page 1 says what yes, unclear and no mean
for x_visible, and page 2 says what to judge the boxes against after an unclear. Only the two pages changed: the
pictures, the sheets and the key came out as they were.

Writes to internals/audit/:
  fsa_audit.zip                             page1.html, page2.html and the JPEGs (long side 1,000 px). Not in git.
  fsa_audit_p1.tsv, fsa_audit_p2.tsv        one row per question, in the order of the page: 416 and 208
  fsa_audit_p1_dj.tsv, fsa_audit_p2_dj.tsv  the rows of 26 photos drawn with seed 0, for the second annotator
  fsa_audit_key.tsv                         item, kind, both row numbers, the existing d1 and c1 verdicts. Not for annotators.

The pages and the sheets show no score, no model output and no earlier verdict. A sheet that was filled in is
never overwritten: the script stops.

    sbatch --time=01:00:00 internals/slurm/cpu_py.sh internals/scripts/v1_audit_pack.py
"""
import csv
import html
import io
import random
import re
import sys
import zipfile
from itertools import groupby
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import base as B  # noqa: E402

OUT = REPO / "internals" / "audit"
LONG, N_DJ, SEED = 1000, 26, 0
RED, BLUE = (220, 30, 30), (30, 90, 230)
P1 = ["row", "photo", "lccn", "x", "x_visible", "notes"]
P2 = ["row", "photo", "lccn", "x", "box_on_x", "all_instances_boxed", "controls_clean", "notes"]
KEY = ["item", "kind", "photo", "lccn", "x", "row_p1", "row_p2", "blue_boxes", "d1", "c1", "second_annotator"]
# A quoted pattern, not {a,b}: scp has used SFTP since OpenSSH 9, which knows * and [] but no braces. It leaves out the key.
SCP = "scp 'ryc2126@insomnia.rcs.columbia.edu:/insomnia001/home/ryc2126/vlm_context/internals/audit/fsa_audit[._][zp]*' ."
ALONE = "Answer each question from the photo alone. Do not count the yes and no answers on a photo."      # Rach, 17 December: on both pages
# Rach, 20 December: what yes, unclear and no mean on page 1, because many X are roles or functions that a photo alone cannot confirm
# ("applicant", "father", "community center"), and the line that goes with it on page 2. A line with a list under it is (line, list).
X_VISIBLE = ("x_visible: is at least one X visible anywhere in this photo? Judge only what you can see in the photo.", [
    "yes: the photo itself shows X, and you could name it without a caption.",
    "unclear: something in the photo could be X but the photo alone does not settle it (a man who may be the foreman, a building that may be a school), "
    "or you cannot tell whether X is there (too small, too dark, hidden).",
    "no: nothing in the photo could be X.",
])
THAT_THING = "If you answered unclear on page 1 because something could be X, judge the boxes against that thing."
STEPS1 = [
    "Fill in your page 1 sheet (fsa_audit_p1.tsv, or fsa_audit_p1_dj.tsv for DJ), one line per question, by the row number shown here. Do the rows that are in your sheet. Allowed values: yes, no, unclear.",
    X_VISIBLE,
    ALONE,
    "The questions of a photo are in random order. If the same X is asked twice for one photo, give the same answer twice. Use notes for anything odd.",
    "Click a photo to see it at full size.",
    "Until this sheet is finished and saved, please do not open page 2, its sheet, the key file, the scores, the repo's eyecheck folder or the other annotator's files.",
]
STOP = ("<b>Finish and save page 1 before you go on.</b> This page draws boxes for some of the objects and not for others, which would give away answers on page 1. "
        "Go on only when every row of your page 1 sheet has an answer and the file is saved.")
STEPS2 = [
    "Fill in your page 2 sheet (fsa_audit_p2.tsv, or fsa_audit_p2_dj.tsv for DJ), by the row number shown here. Page 2 has its own row numbers. Do the rows that are in your sheet. Allowed values: yes, no, unclear.",
    ALONE,
    THAT_THING,
    "box_on_x: is the red box on X? If there are several red boxes, answer yes only if every one of them is on X. A box that is loose or cuts off part of X still counts, and so does a box on a single one when X is plural. If you see no X at all, answer no.",
    "all_instances_boxed: does every visible X lie inside the red boxes? Answer no if any X, or a clear part of one, is outside them. If you see no X at all, answer unclear.",
    "controls_clean: are the dashed blue boxes free of X? Answer no if any of them shows an X or part of one. Leave it empty if there are no blue boxes.",
    "Leave your page 1 answers as they are. If a box shows you an X that you had missed, say so in notes.",
    "Click a picture to see it at full size. Please do not look at the key file, the scores, the repo's eyecheck folder or the other annotator's files before you finish.",
]
CSS = ("body{font:16px/1.45 system-ui,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#191919}img{max-width:100%;max-height:92vh;width:auto;height:auto;display:block}"
       "section{border-top:2px solid #ccc;margin-top:36px}small{color:#666;font-weight:400}ol{padding-left:22px}h3{margin:0}p{margin:6px 0}"
       ".side{display:grid;grid-template-columns:fit-content(1000px) minmax(240px,1fr);gap:24px;align-items:start;margin:8px 0 40px}@media(max-width:800px){.side{grid-template-columns:1fr}}"
       "table{border-collapse:collapse}th,td{text-align:left;vertical-align:top;padding:6px 14px 6px 0;border-bottom:1px solid #ddd}td:first-child{color:#666}"
       ".stop{border:3px solid #c22;padding:14px 18px;font-size:18px}summary{cursor:pointer;font-weight:600;padding:12px 18px;border:1px solid #888;width:fit-content}")


def fit(img):
    s = LONG / max(img.size)
    return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


def dashed(d, box, color, width, dash=14, gap=9):
    x0, y0, x1, y1 = box
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(abs(bx - ax), abs(by - ay))
        ux, uy = (bx - ax) / n if n else 0, (by - ay) / n if n else 0
        t = 0
        while t < n:
            e = min(n, t + dash)
            d.line([(ax + ux * t, ay + uy * t), (ax + ux * e, ay + uy * e)], fill=color, width=width)
            t += dash + gap


def boxed(img, item, sets):
    out = img.copy()
    d = ImageDraw.Draw(out)
    W, H = out.size
    px = lambda b: (b[0] * (W - 1), b[1] * (H - 1), b[2] * (W - 1), b[3] * (H - 1))  # noqa: E731
    n = 0
    for c in ("ctrl1", "ctrl2", "ctrl3"):
        if sets[c]["valid"]:                      # an invalid control set is never used, so it is not shown
            n += 1
            for b in sets[c]["boxes"]:
                dashed(d, px(b), BLUE, 3)
    for b in item["boxes"]:
        d.rectangle(px(b), outline=RED, width=4)
    return out, n


def jpeg(img):
    f = io.BytesIO()
    img.save(f, "JPEG", quality=85)
    return f.getvalue()


def pic(src, alt):
    return f'<a href="{src}"><img src="{src}" alt="{alt}"></a>'


def doc(title, body):
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title>'
            f"<style>{CSS}</style><h1>{title}</h1>\n{body}</html>\n")


def steps(lines):
    out = ""
    for s in lines:
        s, under = s if isinstance(s, tuple) else (s, [])
        out += f"<li>{html.escape(s)}" + ("<ul>" + "".join(f"<li>{html.escape(u)}</li>" for u in under) + "</ul>" if under else "") + "</li>"
    return "<ol>" + out + "</ol>\n"


def by_photo(rows):
    n_photos = len({r["photo"] for r in rows})
    for n, qs in groupby(rows, lambda r: r["photo"]):
        qs = list(qs)
        yield n, f'<h2>Photo {n} of {n_photos} <small>{html.escape(qs[0]["lccn"])}</small></h2>', qs


def page1(rows):
    """rows: row, photo, lccn and x. Nothing here says which of them are present."""
    out = steps(STEPS1)
    for n, head, qs in by_photo(rows):
        photo = pic(f"photos/{n:02d}.jpg", f"photo {n}")
        lines = "".join(f"<tr><td>{r['row']}</td><td>{html.escape(r['x'])}</td></tr>" for r in qs)
        out += (f'<section>{head}<div class="side">{photo}<table><tr><th>Row</th><th>X (x_visible: is at least one visible?)</th></tr>'
                f"{lines}</table></div></section>\n")
    out += '<section><h2>End of page 1</h2><p>Check that every row of your sheet has an answer, and save it. Then go to <a href="page2.html">page 2</a>.</p></section>'
    return doc("FSA photo audit, page 1 of 2: what is visible", out)


def page2(rows):
    """rows: row, photo, lccn, x and blue_boxes, the number of control sets drawn. The content stays folded under the note."""
    out = f'<p class="stop">{STOP}</p>\n<details><summary>Page 1 is finished and saved: show the box checks</summary>\n' + steps(STEPS2)
    for n, head, qs in by_photo(rows):
        photo = pic(f"photos/{n:02d}.jpg", f"photo {n}")
        out += f"<section>{head}"
        for r in qs:
            row, x = r["row"], html.escape(r["x"])
            ask = "box_on_x, all_instances_boxed and controls_clean." if r["blue_boxes"] else "box_on_x and all_instances_boxed. There are no blue boxes here: leave controls_clean empty."
            drawn = pic(f"page2_photos/{row:03d}.jpg", f"page 2, row {row}, boxes drawn")
            out += f'<div class="side">{drawn}<div><h3>Row {row}. X = {x}</h3><p>Fill in {ask}</p><p>The plain photo:</p>{photo}</div></div>\n'
        out += "</section>\n"
    return doc("FSA photo audit, page 2 of 2: the boxes", out + "</details>")


def sheet(cols, rows):
    f = io.StringIO()
    w = csv.DictWriter(f, cols, restval="", delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows({c: r[c] for c in cols if c in r} for r in rows)
    return f.getvalue().encode()


def main():
    B.require_free_space()
    items = B.load_items()
    by_id = {i["id"]: i for i in items}
    matched = B.matched_items(items)
    d1, c1 = B.verdicts("d1", "another_x_outside"), B.verdicts("c1", "verdict")
    photos = sorted({i["lccn"] for i in matched})
    dj = set(random.Random(SEED).sample(photos, N_DJ))
    rng = random.Random(SEED)             # one generator for all shuffles: a new one per photo would give every photo of the same size the same order
    rng.shuffle(photos)

    # the token grid decides which control sets are valid: R2 stored it per item
    import pandas as pd
    t = pd.read_parquet(B.RESULTS / "knockout.parquet", columns=["item", "cond", "rows", "cols", "n_valid_controls"])
    grid = {r.item: (r.rows, r.cols, r.n_valid_controls) for r in t[t.cond == "none"].itertuples()}

    key, files = [], {}
    for n, lccn in enumerate(photos, 1):
        img = fit(B.open_image(lccn))
        files[f"photos/{n:02d}.jpg"] = jpeg(img)
        asked = [i for i in matched if i["lccn"] == lccn]
        asked += [by_id[B.partner_id(i["id"])] for i in asked]
        rng.shuffle(asked)
        for it in asked:
            assert it["lccn"] == lccn
            k = dict(item=it["id"], kind=it["kind"], photo=n, lccn=lccn, x=it["x"], row_p1=len(key) + 1, row_p2="", blue_boxes="", d1="", c1="",
                     second_annotator="yes" if lccn in dj else "no")
            if it["kind"] == "present":
                r, c, nv = grid[it["id"]]
                sets = B.control_sets(it, r, c)
                img2, drawn = boxed(img, it, sets)
                assert sets["n_valid_controls"] == nv == drawn, it["id"]
                k.update(row_p2=1 + sum(q["row_p2"] != "" for q in key), blue_boxes=drawn, d1=d1.get(it["id"], "unchecked"))
                files[f"page2_photos/{k['row_p2']:03d}.jpg"] = jpeg(img2)
            else:
                k["c1"] = c1.get(it["id"], "unchecked")
            key.append(k)

    # what the annotators get: page 1 is made from these four columns only
    one = [dict(row=k["row_p1"], photo=k["photo"], lccn=k["lccn"], x=k["x"]) for k in key]
    two = [dict(row=k["row_p2"], photo=k["photo"], lccn=k["lccn"], x=k["x"], blue_boxes=k["blue_boxes"]) for k in key if k["row_p2"] != ""]
    assert len(one) == 416 and len(two) == 208 and {k["kind"] for k in key if k["row_p2"] != ""} == {"present"}
    html1, html2 = page1(one), page2(two)
    for page, words in ((html1, ("present", "absent", "partner", "kind", "model", "boxes")), (html2, ("present", "absent", "partner", "model"))):
        text = re.sub(r"<style>.*?</style>|<td>.*?</td>|X = .*?</h3>", "", page, flags=re.S).lower()      # without the objects' own names ("Model T Ford")
        for w in words + ("log-odds", "logodds", "verdict", "ld_", "qwen", "d1", "c1", "unchecked", "ambiguous", "evidence", "_p<", "_a<", "_p ", "_a "):
            assert w not in text, f"a page contains {w!r}"

    second = lambda rows: [r for r in rows if r["lccn"] in dj]  # noqa: E731
    sheets = {"fsa_audit_p1.tsv": sheet(P1, one), "fsa_audit_p2.tsv": sheet(P2, two),
              "fsa_audit_p1_dj.tsv": sheet(P1, second(one)), "fsa_audit_p2_dj.tsv": sheet(P2, second(two))}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, blob in sheets.items():
        p = OUT / name
        assert not p.exists() or p.read_bytes() == blob, f"STOP: {p} is not the blank sheet. If it holds answers, move it away first: they are never overwritten."
    for name, blob in {**sheets, "fsa_audit_key.tsv": sheet(KEY, key)}.items():
        (OUT / name).write_bytes(blob)
    with zipfile.ZipFile(OUT / "fsa_audit.zip", "w", zipfile.ZIP_STORED) as z:
        for name, blob in {"page1.html": html1.encode(), "page2.html": html2.encode(), **files}.items():
            z.writestr(f"fsa_audit/{name}", blob)

    print(f"fsa_audit.zip: page1.html, page2.html and {len(files)} JPEGs, {(OUT / 'fsa_audit.zip').stat().st_size / 1e6:.1f} MB; {len(photos)} photos")
    print(f"page 1: {len(one)} rows, {len(second(one))} of them on the second annotator's {len(dj)} photos")
    print(f"page 2: {len(two)} rows, {sum(r['blue_boxes'] > 0 for r in two)} of them with control boxes; {len(second(two))} for the second annotator")
    print(f"\nOn your Mac:\n  {SCP}")
    print("AUDIT PACK OK")


if __name__ == "__main__":
    main()
