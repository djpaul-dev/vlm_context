"""Test of --audit: made-up answers through v1_analyze.py and v1_fsa_tables.py, against code that shares nothing with them.

    srun -n 1 -A edu -p short --cpus-per-task=2 --mem=12G --time=01:00:00 bash internals/slurm/cpu_py.sh internals/scripts/v1_audit_recheck.py

It fills copies of the four sheets with made-up answers, eleven cases, and runs both scripts on them in a temporary folder.
The reader, the rules of the two addenda in predictions.md (the sets not_contradicted, verified and strict), the formulas of
the rows and the bootstrap are written again here.
It also checks that without --audit every file comes out as it is in internals/report/v1/, that mistakes in the sheets stop
the scripts before anything is written, and that a sheet reads the same in eight formats a spreadsheet program may save.
Made for the repo as it is before the audit: the sheets in internals/audit/ as built (plain tab-separated text) and a report
without T13. It writes nothing into the repo. About 25 minutes. Ends with T13 TEST OK, or with the list of failed checks.
"""
import contextlib, csv, io, random, re, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]; I = REPO / "internals"; sys.path[:0] = [str(I / "scripts"), str(I)]
import v1_analyze as Z, v1_fsa_tables as F, v1_audit as AU
COM = I / "report" / "v1"; tmp = Path(tempfile.mkdtemp()); bad = []
def ck(what, ok, info=""):
    print(("ok   " if ok else "FAIL ") + what + (f"  [{info}]" if info != "" else ""), flush=True)
    if not ok: bad.append(what)
tsv = lambda p: list(csv.DictReader(open(p), delimiter="\t"))
key = tsv(I / "audit/fsa_audit_key.tsv"); Q = ("x_visible", "box_on_x", "all_instances_boxed", "controls_clean")
kind = {k["item"]: k["kind"] for k in key}; photo = {k["item"]: k["lccn"] for k in key}; blue = {k["item"]: k["blue_boxes"] not in ("", "0") for k in key}
dj = {k["item"] for k in key if k["second_annotator"] == "yes"}; c1 = {k["item"]: k["c1"] for k in key}
part = lambda i: i[:-2] + "_A"

# ---------------- made-up answers
def rand(seed, vis=.88, fp=.07, on=.85, every=.7, clean=.8, odd=.05):
    r = random.Random(seed); out = {}
    for i in sorted(kind):
        p = kind[i] == "present"; y = lambda q: r.choices(["yes", "no", "unclear", ""], [q * (1 - odd), (1 - q) * (1 - odd), odd * .7, odd * .3])[0]
        out[i] = dict(x_visible=y(vis if p else fp), **({"box_on_x": y(on), "all_instances_boxed": y(every), "controls_clean": y(clean) if blue[i] else r.choice(["", "", "n/a", "yes"])} if p else {}))
    return out
def second(a, seed, keep=.9):
    b = rand(seed); r = random.Random(seed + 99)
    return {i: {q: (v if r.random() < keep else b[i][q]) for q, v in a[i].items()} for i in dj}
good = {i: dict(x_visible="yes", box_on_x="yes", all_instances_boxed="yes", controls_clean="yes" if blue[i] else "") if kind[i] == "present" else dict(x_visible="no") for i in kind}
blank = {i: {q: "" for q in a} for i, a in good.items()}
def only(items): return {i: (good[i] if i in items else {q: "no" if kind[i] == "present" else "yes" for q in good[i]}) for i in kind}
def sheets(a, tag, who=""):
    out = []
    for n, rowcol in (("p1", "row_p1"), ("p2", "row_p2")):
        of = {k[rowcol]: k["item"] for k in key if k[rowcol]}; rr = tsv(I / f"audit/fsa_audit_{n}{who}.tsv")
        for r in rr:
            for q, v in a[of[r["row"]]].items():
                if q in r: r[q] = v.upper() if random.Random(r["row"] + q).random() < .1 else v
        p = tmp / f"{tag}_{n}{who}.tsv"
        with open(p, "w", newline="") as f: w = csv.DictWriter(f, list(rr[0]), delimiter="\t"); w.writeheader(); w.writerows(rr)
        out.append(p)
    return out

# ---------------- the rule and the rows, written again from the addendum
def rule(a, b=None):
    ver, strict, nc = set(), set(), set()
    for i in kind:
        fits = lambda s: (s[i].get("x_visible", "") in ("no", "unclear")) if kind[i] == "absent" else (s[i].get("x_visible", "") in ("yes", "unclear") and s[i].get("box_on_x", "") == "yes")
        if fits(a) and not (b and i in b and not fits(b)): nc.add(i)      # 20 December: the rule must hold on both sheets, the answers need not be the same
        if b and i in b and any(a[i].get(q, "") != b[i].get(q, "") for q in Q if q != "controls_clean" or blue[i]): continue
        if kind[i] == "absent":
            if a[i]["x_visible"] == "no": ver.add(i); strict.add(i)
        elif a[i]["x_visible"] == "yes" and a[i]["box_on_x"] == "yes":
            ver.add(i)
            if a[i]["all_instances_boxed"] == "yes": strict.add(i)
    return dict(not_contradicted=nc, verified=ver, strict=strict)
d = pd.read_parquet(I / "results/v1/fsa_core_qwen3-vl-4b.parquet"); S = {c: g.set_index("item") for c, g in d.groupby("cond")}; n0, a0 = S["none"], S["asserted"]
CT = ["ld_ko_ctrl1", "ld_ko_ctrl2", "ld_ko_ctrl3"]; DRAWS = {}
def est(num, den, items):
    """(value, lo, hi, items, photos) of sum(num)/sum(den); photos resampled with the seed and the order the report uses"""
    if not len(items): return (np.nan,) * 3 + (0, 0)
    ph = sorted({photo[i] for i in items}); ix = {p: k for k, p in enumerate(ph)}; A, B = np.zeros(len(ph)), np.zeros(len(ph))
    for i, x, y in zip(items, num, den): A[ix[photo[i]]] += x; B[ix[photo[i]]] += y
    n = len(ph); DRAWS.setdefault(n, np.random.default_rng(0).integers(0, n, size=(10000, n))); w = DRAWS[n]
    with np.errstate(all="ignore"): v = A[w].sum(1) / B[w].sum(1)
    v = v[np.isfinite(v)]
    return (A.sum() / B.sum(), *np.percentile(v, [2.5, 97.5]), len(items), n)
def rows(ok, s):
    P = sorted(i for i in ok if kind[i] == "present"); N = sorted(i for i in ok if kind[i] == "absent")
    ctl = {i: [v for v in n0.loc[i, CT].astype(float) if v == v] for i in P}; ctla = {i: [v for v in a0.loc[i, CT].astype(float) if v == v] for i in P}
    if s == "main":
        P = [i for i in P if n0.ld_clean[i] > 0 and len(ctl[i]) >= 2]; N = [part(i) for i in P if part(i) in ok]
    has = [i for i in P if ctl[i]]; C = lambda t, c, i: t.ld_clean[i] - np.mean(c[i]); D = lambda t, c, i: t.ld_clean[i] - t.ld_ko_evidence[i] - C(t, c, i)
    y0 = [i for i in P if n0.ld_clean[i] > 0]; y1 = [i for i in P if a0.ld_clean[i] > 0]; one = lambda k: [1.0] * len(k)
    push = lambda col, k: [a0[col][i] - n0[col][i] for i in k]; yes = lambda col, k: [float(a0[col][i] > 0) for i in k]; pr = [i for i in P if part(i) in N]
    y0c = [i for i in y0 if ctl[i]]
    r7 = est([p - q for p, q in zip(push("ld_clean", pr), push("ld_clean", [part(i) for i in pr]))], one(pr), pr)
    return [est([np.mean([v < 0 for v in ctl[i]]) for i in y0c], one(y0c), y0c), est([C(n0, ctl, i) for i in has], one(has), has), est([D(n0, ctl, i) for i in has], one(has), has),
            est([float(n0.ld_ko_evidence[i] < 0) for i in y0], one(y0), y0), est([D(a0, ctla, i) for i in has], [D(n0, ctl, i) for i in has], has),
            est([float(a0.ld_ko_evidence[i] < 0) - float(a0.ld_ko_all[i] < 0) for i in y1], one(y1), y1),
            *(est(push(c, P), push("ld_clean", P), P) for c in ("ld_ko_all", "ld_ko_allbut", "ld_ko_evidence")), *(est(yes(c, P), one(P), P) for c in ("ld_ko_all", "ld_textonly", "ld_greyimg")),
            est([a0.ld_ko_all[i] - a0.ld_greyimg[i] for i in P], one(P), P), r7[:3] + (2 * r7[3], r7[4]), est(yes("ld_clean", N), one(N), N), est(yes("ld_ko_all", N), one(N), N)]
WHAT = [("C1", "P1"), ("C1", "P1"), ("C1", "P2"), ("C1", "P2"), ("C1", "P3"), ("C2", "P4")] + [("C3", "P5")] * 3 + [("C4", "P6")] * 4 + [("C5", "P7"), ("C5", "(P8)"), ("C5", "(P8)")]

# ---------------- one scenario through both scripts
same = lambda a, b: all((x != x and y != y) or abs(x - y) < 1.1e-5 for x, y in zip(a, b))
figures = Z.figures
def run(tag, argv, figs=False):
    out = tmp / tag; (out / "tables").mkdir(parents=True); shutil.copy(COM / "tables/fsa_r2_T0.csv", out / "tables"); Z.OUT, Z.TABLES, Z.FIGS, F.OUT = out, out / "tables", out / "figs", out
    Z.figures = figures if figs else (lambda *a: None); sys.argv = ["x", *map(str, argv)]; f = io.StringIO()
    with contextlib.redirect_stdout(f): Z.main()
    return out, f.getvalue()
def unchanged(out, figs):
    names = [f"tables/{p.name}" for p in (COM / "tables").glob("T*.csv") if not p.name.startswith("T13")] + ([f"figs/{p.name}" for p in (COM / "figs").glob("*.png")] if figs else [])
    return [n for n in names if (out / n).read_bytes() != (COM / n).read_bytes()], len(names)
committed = (COM / "V1_RESULTS.md").read_text()

t = time.time(); out, _ = run("plain", [], figs=True); diff, n = unchanged(out, True)
ck("no flag: V1_RESULTS.md is byte-identical to the committed report", (out / "V1_RESULTS.md").read_bytes() == (COM / "V1_RESULTS.md").read_bytes(), f"{len(committed)} characters, {time.time() - t:.0f} s")
ck("no flag: every T0 to T12 file and every figure is byte-identical", not diff and n == 20, (n, diff)); ck("no flag: no T13 file is written", not list((out / "tables").glob("T13*")))
(tmp / "fp" / "tables").mkdir(parents=True); F.OUT = tmp / "fp"; sys.argv = ["x"]
with contextlib.redirect_stdout(io.StringIO()): F.main()
ck("no flag: the three fsa_r2 files are byte-identical", all((tmp / "fp" / x).read_bytes() == (COM / x).read_bytes() for x in ("fsa_r2_tables.md", "tables/fsa_r2.csv", "tables/fsa_r2_T0.csv")))

r1 = rand(1); no_yes = {i for i in kind if kind[i] == "present" and n0.ld_clean[i] <= 0}; one_main = next(i for i in sorted(kind) if kind[i] == "present" and n0.ld_clean[i] > 0 and n0.loc[i, CT].notna().sum() >= 2 and i in dj)
weak = rand(7, vis=.35, fp=.6, on=.5, every=.3); maybe = {i: dict(good[i], x_visible="unclear") for i in kind}
SC = [("both annotators, ordinary answers", r1, second(r1, 2)), ("first annotator only", r1, None), ("every answer as labelled, both agree", good, {i: good[i] for i in dj}), ("all sheets blank", blank, {i: blank[i] for i in dj}),
      ("one pair verified", only({one_main, part(one_main)}), None), ("one present item, its partner not verified", only({one_main}), None), ("few verified, much disagreement", weak, second(weak, 8, .5)),
      ("only items that say no without a caption", only(no_yes), None), ("absent items only", only({i for i in kind if kind[i] == "absent"}), None),
      ("unclear on page 1 for every item, every box on X", maybe, {i: maybe[i] for i in dj}), ("one annotator says yes or no, the other unclear", good, {i: maybe[i] for i in dj})]
n_dj = len(dj); assert len(kind) == 416 and n_dj == 142
SIZES = {"every answer as labelled, both agree": (416, 416, 416), "all sheets blank": (0, 0, 0), "one pair verified": (2, 2, 2), "one present item, its partner not verified": (1, 1, 1),
         "only items that say no without a caption": (len(no_yes),) * 3, "absent items only": (208, 208, 208), "unclear on page 1 for every item, every box on X": (416, 0, 0),
         "one annotator says yes or no, the other unclear": (416, 416 - n_dj, 416 - n_dj)}
for k, (name, a, b) in enumerate(SC):
    print(f"\n== {name}"); p = sheets(a, f"s{k}"); argv = ["--audit", *p] + (["--audit2", *sheets(b, f"s{k}", "_dj")] if b else [])
    out, text = run(f"s{k}", argv, figs=k == 0); t13 = pd.read_csv(out / "tables/T13.csv", keep_default_na=True); want = rule(a, b)
    lo = {q: {i: v.lower() for i, v in ((i, a[i].get(q, "")) for i in kind)} for q in Q}
    with contextlib.redirect_stdout(io.StringIO()): got = AU.Audit(*(AU.read_audit(*argv[1:3]),) + ((AU.read_audit(*argv[4:6]),) if b else ()))
    ck("the three sets equal the rule, item by item", got.sets == want, {x: len(y) for x, y in want.items()})
    ck("each set is inside the one before", want["strict"] <= want["verified"] <= want["not_contradicted"] and list(got.sets) == ["not_contradicted", "verified", "strict"])
    if name in SIZES: ck("the sizes of the sets are those counted by hand", tuple(len(want[c]) for c in ("not_contradicted", "verified", "strict")) == SIZES[name], SIZES[name])
    fl = pd.read_csv(out / "tables/T13_sets.csv"); okf = len(fl) == 14 and all((fl[fl.kind == kd].n_items.diff().dropna() <= 0).all() for kd in ("present", "absent"))
    for c, items in want.items():
        for kd in ("present", "absent"):
            g = fl[fl.step.str.endswith(f"`{c}`") & (fl.kind == kd)]; it = [i for i in items if kind[i] == kd]
            okf &= len(g) == 1 and (g.n_items.iloc[0], g.n_images.iloc[0]) == (len(it), len({photo[i] for i in it}))
    ck("T13_sets.csv: seven steps, none larger than the one before, and the three sets with the independent counts", bool(okf))
    gap = n = 0; wrong = []
    for s in ("main", "all"):
        for col, ok in want.items():
            g = t13[(t13["set"] == s) & (t13["items"] == col)]; mine = rows(ok, s); assert len(g) == len(mine) == 16 and list(zip(g.claim, g.row)) == WHAT
            for r, m in zip(g.itertuples(), mine):
                n += 1; v = (r.value, r.lo, r.hi); gap = max([gap] + [abs(x - y) for x, y in zip(v, m[:3]) if x == x and y == y])
                if not (same(v, m[:3]) and (r.n_items, r.n_images) == m[3:]): wrong.append((s, col, r.row, r.quantity, v, m))
    ck("T13: every value, interval, item and photo count equals the independent one", not wrong, f"{n} rows, largest gap {gap:.1e}; items per row {int(t13[t13['items'] != 'every item'].n_items.min())} to {int(t13[t13['items'] != 'every item'].n_items.max())}")
    for w in wrong[:4]: print("       ", w)
    t12 = pd.read_csv(COM / "tables/T12.csv"); t12 = t12[(t12.dataset == "fsa") & t12.row.str.startswith("P")]; e = t13[(t13["items"] == "every item") & (t13["set"] == "main") & (t13.row != "(P8)")]
    ck("T13, every item: the 14 FSA rows of T12, unchanged", len(t12) == len(e) == 14 and (t12[["row", "quantity", "value", "lo", "hi", "n_items", "n_images"]].to_numpy() == e[["row", "quantity", "value", "lo", "hi", "n_items", "n_images"]].to_numpy()).all())
    rep = (out / "V1_RESULTS.md").read_text(); i, j = rep.index("## FSA audit"), rep.index("## Item flow"); sec = rep[i:j]
    ck("report: without the new section and the one limit line it is the committed report", (rep[:i] + rep[j:]).replace(Z.FSA_LIMIT_AUDITED, Z.FSA_LIMIT) == committed)
    diff, m = unchanged(out, k == 0); ck(f"T0 to T12{' and the figures' if k == 0 else ''}: byte-identical", not diff, (m, diff))
    body = [l for l in sec.splitlines() if re.match(r"\| C\d \|", l)]
    ck("report: 32 rows shown, each with every item and the three sets, none scored", len(body) == 32 and all(l.count("|") == 12 for l in body) and not re.search(r"\bmet\b|\bholds\b|CONFIRMED", sec, re.I), f"{sum('n/a' in l for l in body)} with an n/a")
    head = [l for l in sec.splitlines() if l.startswith("| Claim |")]; ck("report: the columns are every item, not contradicted, verified, strict", len(head) == 2 and all([c.strip() for c in l.split("|")[4:-1:2]] == ["Every item", "Not contradicted", "Verified", "Strict"] for l in head))
    n_c1, m_c1 = (sum(kind[i] == "absent" and c1[i] == "present" for i in want[c]) for c in ("verified", "not_contradicted"))
    ck("report: counts of absent items in the sets that c1 found present", f"had found X present: {n_c1}. In `not_contradicted`: {m_c1}." in sec, (n_c1, m_c1))
    ck("report: says so when DJ's sheets are missing", ("not yet the sets" in sec) == (b is None))
    if b:
        ag = pd.read_csv(out / "tables/T13_agreement.csv").set_index("question"); okk = True; line = []
        for q in Q:
            pr = [(a[i].get(q, ""), b[i].get(q, "")) for i in b if kind[i] == "present" or q == "x_visible"]
            if q == "controls_clean": pr = [(a[i][q], b[i][q]) for i in b if kind[i] == "present" and blue[i]]
            di = sum(x != y for x, y in pr); pr = [x for x in pr if all(x)]; n = len(pr)
            po = sum(x == y for x, y in pr) / n if n else np.nan; pe = sum(sum(x == l for x, _ in pr) * sum(y == l for _, y in pr) for l in ("yes", "no", "unclear")) / n ** 2 if n else np.nan
            kap = (po - pe) / (1 - pe) if n and pe < 1 else np.nan; okk &= same((ag.same[q], ag.kappa[q]), (po, kap)) and (ag.n_items[q], ag.n_differ[q]) == (n, di); line.append(f"{q} {kap:.2f} on {n}, {di} differ")
        ck("kappa, agreement and items left out: equal the independent ones", okk, "; ".join(line))
    sys.argv = ["x", *map(str, argv)]; f = io.StringIO()
    with contextlib.redirect_stdout(f): F.main()
    made = sorted(x.name for x in out.glob("fsa_r2_tables*.md")); exp = sorted(f"fsa_r2_tables_{c}.md" for c, ok in want.items() if any(kind[i] == "present" for i in ok)); ck("v1_fsa_tables.py: tables for each set that has a present item", made == exp, made)
    g2 = 0
    for c in want:
        q = out / f"tables/fsa_r2_{c}.csv"
        if q.exists():
            x = pd.read_csv(q).rename(columns={"set": "s"}); x["cond"] = x.cond.fillna("none"); ref = t13[(t13["items"] == c) & (t13.n_items > 0)]
            for r in ref.itertuples():
                z = x[(x.s == r.set) & (x.measure == r.measure) & (x.cond == ("none" if "`none`" in r.quantity and "asserted" not in r.quantity else "asserted")) & (x.group.isna() | x.group.isin(["present and absent", "every absent item"]))]
                if len(z) == 1: g2 = max(g2, abs(z.value.iloc[0] - r.value) if not re.search("grey|no image", r.quantity) else 0); ok2 = (z.n_items.iloc[0], z.n_images.iloc[0]) == (r.n_items, r.n_images); assert ok2, (r, z)
                else: print("        not matched", r.set, r.measure, len(z))
    ck("R2 tables on the audited sets: same numbers as T13, where both use our own passes", g2 < 1.1e-5, f"largest gap {g2:.1e}")
    if k in (0, 3, 4): print("\n".join(l[:330] for l in sec.splitlines()[:60]))

# ---------------- mistakes must stop it before anything is written
def stops(what, argv, text):
    out = tmp / re.sub(r"\W", "", what); Z.OUT, Z.TABLES, Z.FIGS = out, out / "tables", out / "figs"; sys.argv = ["x", *map(str, argv)]
    try:
        with contextlib.redirect_stdout(io.StringIO()): Z.main()
        ck(f"stops on {what}", False, "no error")
    except (AssertionError, SystemExit) as e: ck(f"stops on {what}", text in str(e) and not out.exists(), str(e).replace(str(tmp) + "/", "")[:230])
print("\n== mistakes"); p, q = sheets(r1, "m"), sheets(second(r1, 2), "m", "_dj")
stops("the second annotator's sheets under --audit", ["--audit", *q], "go to --audit2"); stops("the two annotators swapped", ["--audit", *q, "--audit2", *p], "go to --audit2"); stops("--audit2 alone", ["--audit2", *q], "needs --audit")
stops("page 2 given first", ["--audit", *p[::-1]], "page 1 sheet, then the page 2 sheet")
old = tmp / "old_p2.tsv"; old.write_text("\n".join("\t".join(c for j, c in enumerate(l.split("\t")) if j != 4) for l in p[1].read_text().splitlines()) + "\n"); stops("a page 2 sheet of the pack without box_on_x", ["--audit", p[0], old], "an older page 2 sheet cannot be used")
print("\n== what spreadsheet programs do to a file")
def quiet(*p):
    with contextlib.redirect_stdout(io.StringIO()): return AU.read_audit(*p)
base = sheets(r1, "b"); ref = quiet(*base)
def form(tag, enc=lambda t: t.encode(), sep="\t", order=None, note='odd: "a, b"; it\u2019s\nlate'):
    out = []
    for n, p in enumerate(base):
        rr = tsv(p)
        for r in rr: r["notes"] = note
        if order: order(rr)
        f = io.StringIO(); w = csv.DictWriter(f, list(rr[0]), delimiter=sep, lineterminator="\r\n"); w.writeheader(); w.writerows(rr); q = tmp / f"form{n}.tsv"; q.write_bytes(enc(f.getvalue())); out.append(q)
    ck(f"reads the same from: {tag}", quiet(*out) == ref)
form("UTF-16 with tabs (Excel: Unicode text)", lambda t: t.encode("utf-16")); form("commas and a BOM (Excel: CSV UTF-8)", lambda t: t.encode("utf-8-sig"), ","); form("semicolons", sep=";"); form("Mac Roman", lambda t: t.encode("mac_roman"))
form("sorted by X", order=lambda rr: rr.sort(key=lambda r: r["x"])); form("old Mac line ends", lambda t: t.replace("\r\n", "\r").encode(), note="x"); form("blank lines at the end", lambda t: (t + "\t\t\t\t\t\t\r\n\r\n").encode())
form("capitals and spaces", lambda t: re.sub(r"\t(yes|no|unclear)(?=\t)", lambda m: "\t " + m[1].upper() + " ", t).encode())
shutil.rmtree(tmp); print("\nT13 TEST OK" if not bad else f"\nT13 TEST FAILED: {bad}")
