"""Check of the audit pack in internals/audit/ as built on 20 December: the zip, the four sheets and the key. Read only.

    srun -n 1 -A edu -p short --cpus-per-task=2 --mem=8G --time=00:30:00 bash internals/slurm/cpu_py.sh internals/scripts/v1_audit_pack_check.py

It reads the finished files with a parser of its own and compares them with DJ's item list, the source photos, the
first pack (commit 711d57d) and the build of 17 December. The last part holds the wording of 20 December as Rach wrote it.
It prints counts and shares of the two kinds of question, never the kind of a row. Ends with PACK CHECK OK, or with the
list of failed checks. About 3 minutes.
"""
import collections, csv, glob, io, re, subprocess, sys, zipfile, zlib
from html.parser import HTMLParser
from pathlib import Path
import numpy as np
from PIL import Image
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "internals" / "scripts"), str(REPO / "internals")]
import base as B
A = REPO / "internals" / "audit"
OLD = "711d57d"          # the first pack: one sheet per annotator, with the same photos, the same 26 for the second annotator and the same verdicts in the key
BEFORE = "eeb81a0"       # the commit before the wording of 20 December
bad = []
def ck(what, ok, info=""):
    print(("ok   " if ok else "FAIL ") + what + (f"  [{info}]" if info != "" else ""))
    if not ok: bad.append(what)
tsv = lambda b: list(csv.DictReader(io.StringIO(b.decode()), delimiter="\t"))
raw = {p.name: p.read_bytes() for p in A.glob("*.tsv")}
p1, p2, p1d, p2d, key = (tsv(raw[f"fsa_audit_{n}.tsv"]) for n in ("p1", "p2", "p1_dj", "p2_dj", "key"))
git = lambda f: subprocess.run(["git", "-C", str(REPO), "show", f"{OLD}:internals/audit/{f}"], capture_output=True, check=True).stdout

# ---- files
ck("folder holds only the five annotator files and the key", sorted(p.name for p in A.iterdir()) == sorted(["fsa_audit.zip", "fsa_audit_key.tsv", "fsa_audit_p1.tsv", "fsa_audit_p1_dj.tsv", "fsa_audit_p2.tsv", "fsa_audit_p2_dj.tsv"]), [p.name for p in A.iterdir()])
got = sorted(Path(f).name for f in glob.glob(str(A / "fsa_audit[._][zp]*")))
ck("the scp pattern takes the five and not the key", got == ["fsa_audit.zip", "fsa_audit_p1.tsv", "fsa_audit_p1_dj.tsv", "fsa_audit_p2.tsv", "fsa_audit_p2_dj.tsv"], got)
z = zipfile.ZipFile(A / "fsa_audit.zip"); names = [n.filename for n in z.infolist()]
want = ["fsa_audit/page1.html", "fsa_audit/page2.html"] + [f"fsa_audit/photos/{i:02d}.jpg" for i in range(1, 79)] + [f"fsa_audit/page2_photos/{i:03d}.jpg" for i in range(1, 209)]
ck("zip: two pages, 78 plain photos, 208 boxed pictures, nothing else", sorted(names) == sorted(want) and z.testzip() is None, len(names))

# ---- pages, parsed
class P(HTMLParser):
    def __init__(s): super().__init__(); s.ev = []
    def handle_starttag(s, t, a): s.ev.append(("<", t, tuple(a)))
    def handle_endtag(s, t): s.ev.append((">", t))
    def handle_data(s, d):
        if d.strip(): s.ev.append(("t", d))
def parse(name):
    p = P(); p.feed(z.read(f"fsa_audit/{name}").decode()); return p.ev
e1, e2 = parse("page1.html"), parse("page2.html")
# page 1: cut into sections; inside, every <tr> with <td>
def sections(ev):
    out, cur = [], None
    for e in ev:
        if e[:2] == ("<", "section"): cur = []
        elif e == (">", "section"): out.append(cur); cur = None
        elif cur is not None: cur.append(e)
    return out
sec = sections(e1); end = sec.pop()
ck("page 1: 78 photo sections and the end note", len(sec) == 78 and any("save it" in e[1] for e in end if e[0] == "t"))
rows, shapes, frames = [], collections.Counter(), collections.Counter()
for s in sec:
    head = [e[1] for e in s if e[0] == "t"][:2]
    n, lccn = re.fullmatch(r"Photo (\d+) of 78 ", head[0])[1], head[1]
    i, frame = 0, []
    while i < len(s):
        if s[i][:2] == ("<", "tr") and s[i + 1][:2] == ("<", "td"):
            j = s.index((">", "tr"), i); tr = s[i:j + 1]; txt = [e[1] for e in tr if e[0] == "t"]
            assert len(txt) == 2
            rows.append(dict(row=txt[0], photo=n, lccn=lccn, x=txt[1]))
            shapes[str([e if e[0] != "t" else "text" for e in tr])] += 1; i = j
        else: frame.append(s[i])
        i += 1
    frames[str(frame).replace(lccn, "LCCN").replace(f"photos/{int(n):02d}.jpg", "PHOTO").replace(f"photo {n}'", "photo N'").replace(f"Photo {n} of", "Photo N of")] += 1
ck("page 1: every question has the same markup once row and X are taken out", len(shapes) == 1, shapes)
ck("page 1: every photo section is the same around its questions", len(frames) == 1, len(frames))
ck("page 1: the only pictures are the 78 plain photos", [dict(e[2])["src"] for e in e1 if e[:2] == ("<", "img")] == [f"photos/{i:02d}.jpg" for i in range(1, 79)])
strip = lambda rr: [{c: r[c] for c in ("row", "photo", "lccn", "x")} for r in rr]
ck("page 1 and its sheet: the same 416 rows in the same order", rows == strip(p1) and len(p1) == 416)
src1 = z.read("fsa_audit/page1.html").decode()
ck("page 1 source: no item id, no word for the kinds", not re.search(r"_A\d+_|present|absent|partner|\bkind\b|verdict|comment|<!--", src1))
ck("page 1 sheet: header without kind, every answer cell empty", raw["fsa_audit_p1.tsv"].split(b"\n")[0] == b"row\tphoto\tlccn\tx\tx_visible\tnotes" and all(r["x_visible"] == r["notes"] == "" for r in p1 + p1d))
ck("page 2 sheet: header, every answer cell empty", raw["fsa_audit_p2.tsv"].split(b"\n")[0] == b"row\tphoto\tlccn\tx\tbox_on_x\tall_instances_boxed\tcontrols_clean\tnotes" and all(r["box_on_x"] == r["all_instances_boxed"] == r["controls_clean"] == r["notes"] == "" for r in p2 + p2d))

# ---- the key against DJ's items and verdicts
items = {i["id"]: i for i in B.load_items()}
m = B.matched_items(list(items.values())); ids = {i["id"] for i in m} | {i["id"][:-2] + "_A" for i in m}
ck("key: the 208 matched items and their 208 partners, once each", sorted(k["item"] for k in key) == sorted(ids) and len(ids) == 416)
ck("key: photo, X and kind are those of the item", all((k["lccn"], k["x"], k["kind"]) == (items[k["item"]]["lccn"], items[k["item"]]["x"], items[k["item"]]["kind"]) for k in key))
ck("key: row_p1 is 1 to 416 and points at the sheet's row", [k["row_p1"] for k in key] == [str(i) for i in range(1, 417)] and all((k["photo"], k["lccn"], k["x"]) == (r["photo"], r["lccn"], r["x"]) for k, r in zip(key, p1)))
kp = [k for k in key if k["row_p2"]]
ck("key: row_p2 is 1 to 208, present items only, and points at the sheet's row", [k["row_p2"] for k in kp] == [str(i) for i in range(1, 209)] and {k["kind"] for k in kp} == {"present"} and all((k["photo"], k["lccn"], k["x"]) == (r["photo"], r["lccn"], r["x"]) for k, r in zip(kp, p2)))
okey = {r["item"]: r for r in tsv(git("fsa_audit_key.tsv"))}
ck("key: d1, c1 and second annotator as in the first pack", all((k["d1"], k["c1"], k["second_annotator"]) == (okey[k["item"]]["d1"], okey[k["item"]]["c1"], okey[k["item"]]["second_annotator"]) for k in key))
ck("photo order as in the first pack", list(dict.fromkeys(r["lccn"] for r in p1)) == list(dict.fromkeys(r["lccn"] for r in okey.values())))
dj = {r["lccn"] for r in tsv(git("fsa_audit_blind_dj.tsv"))}
ck("second annotator: the same 26 photos, every row of them, unchanged row numbers", len(dj) == 26 and p1d == [r for r in p1 if r["lccn"] in dj] and p2d == [r for r in p2 if r["lccn"] in dj], (len(p1d), len(p2d)))

# ---- does the order give anything away?
by = collections.defaultdict(list)
for k in key: by[k["photo"]].append(k["kind"] == "present")
first = sum(v[0] for v in by.values()); last = sum(v[-1] for v in by.values())
auc = [np.mean([(i < j) + 0.0 for i, a in enumerate(v) for j, b in enumerate(v) if a and not b]) for v in by.values()]
pairs = [v for v in by.values() if len(v) == 2]
alt = sum(v == sorted(v) or v == sorted(v, reverse=True) for v in by.values() if len(v) > 2)
print(f"     order: first question present in {first} of 78 photos, last in {last}; a present question comes before an absent one in {100 * np.mean(auc):.0f}% of pairs (mean over photos); "
      f"photos with one pair: present first in {sum(v[0] for v in pairs)} of {len(pairs)}; photos with more where all of one kind come first: {alt} of {78 - len(pairs)}")
rng = np.random.default_rng(1); sim = [np.mean([np.mean([(i < j) + 0.0 for i, a in enumerate(w) for j, b in enumerate(w) if a and not b]) for w in (rng.permutation(v) for v in by.values())]) for _ in range(2000)]
ck("order: within what random orders give", np.quantile(sim, .025) <= np.mean(auc) <= np.quantile(sim, .975), f"random orders: {100 * np.quantile(sim, .025):.0f}% to {100 * np.quantile(sim, .975):.0f}%")

# ---- page 2
k0 = next(i for i, e in enumerate(e2) if e[:2] == ("<", "details")); k1 = e2.index((">", "details"))
out_t = " ".join(e[1] for e in e2[:k0] if e[0] == "t")
ck("page 2: opens folded, with only the note outside", e2[k0] == ("<", "details", ()) and "Finish and save page 1 before you go on." in out_t and not any(e[:2] in (("<", "img"), ("<", "h3")) for e in e2[:k0] + e2[k1:]), out_t[-60:])
r2, pics = [], []
for s in sections(e2):
    t = [e[1] for e in s if e[0] == "t"]; n, lccn = re.fullmatch(r"Photo (\d+) of 78 ", t[0])[1], t[1]
    im = [dict(e[2])["src"] for e in s if e[:2] == ("<", "img")]
    q = [x for x in t if x.startswith("Row ")]; f = [x for x in t if x.startswith("Fill in")]
    assert len(q) == len(f) and len(im) == 2 * len(q)
    for a, b, i, pl in zip(q, f, im[::2], im[1::2]):
        mm = re.fullmatch(r"Row (\d+)\. X = (.*)", a)
        r2.append(dict(row=mm[1], photo=n, lccn=lccn, x=mm[2])); pics.append((mm[1], i, pl, n, "no blue boxes here" in b))
ck("page 2 and its sheet: the same 208 rows in the same order", r2 == strip(p2) and len(p2) == 208)
ck("page 2: each row shows its own boxed picture and the plain photo of its section", all(i == f"page2_photos/{int(r):03d}.jpg" and pl == f"photos/{int(n):02d}.jpg" for r, i, pl, n, _ in pics))
import pandas as pd
t = pd.read_parquet(B.RESULTS / "knockout.parquet", columns=["item", "cond", "rows", "cols", "n_valid_controls"]); t = t[t.cond == "none"].set_index("item")
ck("page 2: 'no blue boxes' exactly where R2 has no valid control set", all((nb, k["blue_boxes"]) == (t.n_valid_controls[k["item"]] == 0, str(t.n_valid_controls[k["item"]])) for (_, _, _, _, nb), k in zip(pics, kp)), sum(nb for *_, nb in pics))

# ---- the pictures themselves
load = lambda n: np.asarray(Image.open(io.BytesIO(z.read("fsa_audit/" + n))).convert("RGB")).astype(int)
plain = {}
worst = 0
for n, lccn in enumerate(dict.fromkeys(r["lccn"] for r in p1), 1):
    a = load(f"photos/{n:02d}.jpg"); src = B.open_image(lccn); s = np.asarray(src.resize((a.shape[1], a.shape[0]), Image.LANCZOS)).astype(int)
    assert max(a.shape[:2]) == 1000 and abs(a.shape[1] / a.shape[0] - src.width / src.height) < 2e-3
    worst = max(worst, np.abs(a - s).mean()); plain[n] = a
ck("plain photos: the source photo at 1,000 px, nothing drawn on it", worst < 4, f"largest mean gap {worst:.2f} of 255")
def edge(b, W, H, m=160, inside=0):      # inside: the red line is 4 px wide and drawn inwards; JPEG dims the colour of its outermost pixel
    x0, y0, x1, y1 = b[0] * (W - 1) + inside, b[1] * (H - 1) + inside, b[2] * (W - 1) - inside, b[3] * (H - 1) - inside; u = np.linspace(0, 1, m)
    xs = np.r_[x0 + u * (x1 - x0), x0 + u * (x1 - x0), np.full(m, x0), np.full(m, x1)]; ys = np.r_[np.full(m, y0), np.full(m, y1), y0 + u * (y1 - y0), y0 + u * (y1 - y0)]
    return np.clip(xs.round().astype(int), 0, W - 1), np.clip(ys.round().astype(int), 0, H - 1)
red, blue, stray = [], [], []
for (r, i, pl, n, nb), k in zip(pics, kp):
    a, base, it = load(i), plain[int(n)], items[k["item"]]; H, W = a.shape[:2]; assert a.shape == base.shape
    isred = (a[..., 0] - np.maximum(a[..., 1], a[..., 2]) > 60); isblue = (a[..., 2] - a[..., 0] > 60)
    near = np.zeros((H, W), bool)
    def mark(b):
        x, y = edge(b, W, H, 1200)
        for dx in range(-9, 10):
            for dy in range(-9, 10): near[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)] = True
    for b in it["boxes"]: x, y = edge(b, W, H, inside=1.5); red.append(isred[y, x].mean()); mark(b)
    cs = B.control_sets(it, int(t.rows[k["item"]]), int(t.cols[k["item"]]))
    for c in ("ctrl1", "ctrl2", "ctrl3"):
        if cs[c]["valid"]:
            for b in cs[c]["boxes"]: x, y = edge(b, W, H); blue.append(isblue[y, x].mean()); mark(b)
    stray.append(((isred | isblue) & ~near & (np.abs(a - base).max(-1) > 60)).sum())
ck("boxed pictures: red along every edge of X's own boxes", min(red) > .95, f"{len(red)} boxes, lowest share {min(red):.2f}")
ck("boxed pictures: dashed blue along every valid control box", min(blue) > .3, f"{len(blue)} boxes, shares {min(blue):.2f} to {max(blue):.2f}")
ck("boxed pictures: no other lines", max(stray) == 0, f"largest stray count {max(stray)}")

# ---- 20 December: the wording, and nothing else
ALONE = "Answer each question from the photo alone. Do not count the yes and no answers on a photo."
X_VISIBLE = ["x_visible: is at least one X visible anywhere in this photo? Judge only what you can see in the photo.",
             "yes: the photo itself shows X, and you could name it without a caption.",
             "unclear: something in the photo could be X but the photo alone does not settle it (a man who may be the foreman, a building that may be a school), or you cannot tell whether X is there (too small, too dark, hidden).",
             "no: nothing in the photo could be X."]
THAT_THING = "If you answered unclear on page 1 because something could be X, judge the boxes against that thing."
def listed(ev):
    """(depth, text) of every list item before the first photo: 1 for an instruction, 2 for a line under one"""
    out, depth = [], 0
    for i, e in enumerate(ev):
        if e[:2] == ("<", "section"): break
        if e[0] == "<" and e[1] in ("ol", "ul"): depth += 1
        elif e[0] == ">" and e[1] in ("ol", "ul"): depth -= 1
        elif e[:2] == ("<", "li"): assert ev[i + 1][0] == "t"; out.append((depth, ev[i + 1][1]))
    return out
l1, l2 = listed(e1), listed(e2); t1, t2 = [t for _, t in l1], [t for _, t in l2]
print("     page 1:", *(("    " * d) + "- " + t for d, t in l1), sep="\n   "); print("     page 2:", *(("    " * d) + "- " + t for d, t in l2), sep="\n   ")
k = t1.index(X_VISIBLE[0]) if X_VISIBLE[0] in t1 else -1
ck("page 1: the x_visible line and its three lines, word for word, as the second instruction", k == 1 and l1[1:5] == [(1, X_VISIBLE[0])] + [(2, t) for t in X_VISIBLE[1:]] and [d for d, _ in l1].count(2) == 3)
ck("page 1: the other five instructions are those of 17 December", len(l1) == 9 and [d for d, _ in l1[5:]] == [1] * 4 and t1[0].startswith("Fill in your page 1 sheet") and t1[5] == ALONE and t1[6].startswith("The questions of a photo are in random order.") and t1[7] == "Click a photo to see it at full size." and t1[8].startswith("Until this sheet is finished and saved"))
ck("page 2: the new line, word for word, once, after the line on the photo alone and before the three questions", l2.count((1, THAT_THING)) == 1 and t2[1:4] == [ALONE, THAT_THING, t2[3]] and t2[3].startswith("box_on_x: is the red box on X?") and all(d == 1 for d, _ in l2) and len(l2) == 8)
words = lambda ev: " ".join(e[1] for e in ev if e[0] == "t")
ck("each new line is on its page only, once", all(words(e1).count(t) == 1 and words(e2).count(t) == 0 for t in X_VISIBLE[1:]) and words(e1).count(X_VISIBLE[0]) == 1 and words(e2).count(THAT_THING) == 1 and words(e1).count(THAT_THING) == 0)
ck("the line on the photo alone is on both pages, once", t1.count(ALONE) == 1 and t2.count(ALONE) == 1 and words(e1).count(ALONE) == 1 and words(e2).count(ALONE) == 1)
fills = collections.Counter(e[1] for e in e2 if e[0] == "t" and e[1].startswith("Fill in") and "sheet" not in e[1])
ck("page 2: box_on_x is asked on all 208 rows", sum(fills.values()) == 208 and all(k.startswith("Fill in box_on_x") for k in fills), dict(fills))
PICS = "de95418c26f53168f01e0ec9d7119d66fcf2b5517e7a7705cdf48801f048bf2976ab27b7c1fe3e98ab23b6acd395734b647fef3d50dec43974f449e6a8e31c8b79a5da471522559277b96627460bcbbef10e17a90b8a7fc93f16ceab3b7f50ea644e0535429255470bfad9f022181f6716165e6a56647567b2ffe126361b4929fb1c89e2093636a1e624714f655809170bab5cfc6da80e16abdddc56f1e6969d2eb57417d0a264515520eaf42b3fee400c1634d679dc937c0527041b99a4e71e54c296eabd971e5f334033f02119300414350dcea3a40ded0ac2b1e3d1f773c1d2246bcf00e1dda09a1646f030ac31a9f4e28ad6e6db256ecf9570f4b00f01b383f2fa05b04d545c53314775349d636290df6681bc866b2c167fd8fc8af5a5322ebd15b37d6b6d44597608c1059a09f6b524f6e2b459abcc6bb5bc0000130d3071b7e43913a33990b664bb2cc8f8da969ef0ca75d7f816e6557aa3a14d49a6a0bd6e8732c9204c756f5620d778d30ca103016734678f4e7ae9989638c95fa1595fe7fe4db0a84895f9db043bdc54e53d0140db636f9c67a53e1e9571b14a9a614cf5c5e19e04da93d0b2f170b9617c1b2520e67202ad28a5f007adc8012b51c643d62c78012b51c6587be773dbf82ec6db84e56866e479e70c6f4385321393bb69d1f77aa861ee9e8729bcee89fe3a791dc7bfc251cc7a2ad2b3e6ab58efb6fc842e4e1d52b536f086ee1bde28ddb3928d340eff254dff216c9ff682b05931897baca2260c3c47eb982aa8f0b075c54eddd8658ef2eecd0a7de0b8b741863d18b0c1213f68bb0ed4f6b8f188f9cac45b93e099c1efe2a2cf337069562ae22e09965ebcb85abe02130992b7189af015f07abb41bb90187be04c48a7ae1a840c5664d5010226a5f8a3f21af01f5875105ff7695efa39e91cd05202a22e4ee16cb66c3e0cd8ee3d2f2b750242ff55f1c4f99c9d8890ff96e2d3150b49c91faade2872238a33a8ee172054811f7f124660ca861264b840f73780f169d4786c2c57efc16348a04bf8fe9c8c38ee44cbab9c4c2f9314b1c903e00a05fd505c44ace3a55ac13c4e94eedf897b1cf62d9bcb198825f1c20bac785ecf42ba05ab87fe9f6d6d73a156c9b73b1ec8bb194aa0667fbb8e4261340bc405f0653a9098d3ccfd1a9cd422a7d0d5c621cf53e984c98d917fc8f1d8c4261154f521353aa6ec1f65954a188d94cf2871b5fba5752c5d90ffe28fde5b8a06f6082ffe4aa06a4981c7756ef0e9e280408d6715ee86b6bbe58250d99261d9f04357040063c4174bbc5ba32b0d45c7a40c5eb8f2c65811d84ef2814c577da6b98e173b8d64f0222472d86302d1b201c3ae8992eec6b3a2f2f77af7d7ce117e5911dd1e4f3181d6acbdbc72b9fd470a8647a8ad1be63b2360fa3cdc52c89236af96e086350025360ef60fd67ca6fc966d0d731a6e2eb97f6bafa532f7837dca514af76d4aa4a33a87fbbf4a82f5add84d9e91069398c3059e2768662c0f4f91e0fd7c9500fafe7822554321f4c2697ec97f2a38c5c4a12829c47c2a62161004d5228ecddf634584ab46049234b43d8b2a1a3b666c0fb8eaed18a11e9b4be4d61940fd1f"          # the 286 pictures of the build of 17 December, in the order of their names: CRC-32, 8 hex digits each
now = {i.filename: i.CRC for i in z.infolist()}; pics = sorted(n for n in now if n.endswith(".jpg"))
ck("zip: every picture is the one of 17 December", len(pics) == 286 and "".join(f"{now[n]:08x}" for n in pics) == PICS)
P17 = {"fsa_audit/page1.html": 1085523558, "fsa_audit/page2.html": 2512006482}          # the two pages of 17 December
ck("zip: both pages differ from those of 17 December", all(now[n] != c for n, c in P17.items()))
import v1_audit_pack as K
one = [dict(row=int(k["row_p1"]), photo=int(k["photo"]), lccn=k["lccn"], x=k["x"]) for k in key]
two = [dict(row=int(k["row_p2"]), photo=int(k["photo"]), lccn=k["lccn"], x=k["x"], blue_boxes=int(k["blue_boxes"])) for k in key if k["row_p2"]]
made = lambda: {"fsa_audit/page1.html": zlib.crc32(K.page1(one).encode()), "fsa_audit/page2.html": zlib.crc32(K.page2(two).encode())}
ck("the builder's page functions, given the rows of the key, give the two pages in the zip", made() == {n: now[n] for n in P17})
K.STEPS1 = [s[0] if isinstance(s, tuple) else s for s in K.STEPS1]; K.STEPS2 = [s for s in K.STEPS2 if s != THAT_THING]
ck("without the new lines they give the two pages of 17 December, byte for byte: nothing else on the pages changed", made() == P17)
hd = lambda f: subprocess.run(["git", "-C", str(REPO), "show", f"{BEFORE}:internals/audit/{f}"], capture_output=True, check=True).stdout
same = {f: raw[f] == hd(f) for f in ("fsa_audit_p1.tsv", "fsa_audit_p2.tsv", "fsa_audit_p1_dj.tsv", "fsa_audit_p2_dj.tsv", "fsa_audit_key.tsv")}
ck("the four sheets and the key: byte-identical to the commit before", all(same.values()), same)

dup = collections.Counter((r["photo"], r["x"]) for r in p1)
print("     X asked twice on one photo:", sum(v > 1 for v in dup.values()), "times")
print("PACK CHECK OK" if not bad else f"PACK CHECK FAILED: {bad}")
