"""R0 step 4 checks: the list in brief section 6 ("Checks after the download"), plus a few that
pin down "the same data as DJ". CPU only. Reads, and never writes, under $VLMCTX_SCRATCH/data and
$VLMCTX_SCRATCH/outputs.

Writes internals/report/download_checks.md and internals/parity_items.txt (R0 step 5).
Ends by asserting every check, and exits non-zero if one fails.
"""
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from vlm_context import config, data, extra, perturb  # noqa: E402

OUT = config.OUT_DIR
lines, fails = [], []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def check(name, ok, detail=""):
    say(f"- {'PASS' if ok else '**FAIL**'}: {name}" + (f" ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def tsv(name):
    with open(REPO / "eyecheck" / name) as f:
        return list(csv.DictReader(f, delimiter="\t"))


say("# R0 download checks")
say()
say(f"Scratch: `{config.SCRATCH}`. Output folder read: `{OUT}`.")
check("VLMCTX_SCRATCH is set and is not DJ's default path",
      os.environ.get("VLMCTX_SCRATCH") == str(config.SCRATCH) and "dp3449" not in str(config.SCRATCH))
man_p = config.SCRATCH / "internals" / "download_manifest.json"
if man_p.exists():
    man = json.loads(man_p.read_text())
    say(f"Dataset `{man['dataset']}` at commit `{man['dataset_sha']}` (last modified {man['dataset_last_modified']}), "
        f"{len(man['dataset_files'])} files, {sum(v or 0 for v in man['dataset_files'].values()) / 1e6:.0f} MB.")
    say(f"Model `{man['model']}` snapshot `{man['model_snapshot']}` (last modified {man['model_last_modified']}).")
say()

# ---------------------------------------------------------------- files
say("## Files")
need = ["claims.jsonl", "items.jsonl", "hard_absent.jsonl"]
check("data/ has claims.jsonl, items.jsonl, hard_absent.jsonl", all((config.DATA_DIR / n).is_file() for n in need))
r12 = ["erase.jsonl", "textonly.jsonl"]
r3 = ["erase_filler.jsonl", "gradblur.jsonl", "globalblur.jsonl", "grey.jsonl", "inpaint.jsonl", "hardabsent.jsonl"]
check("rounds 1-2 score files are there", all((OUT / n).is_file() for n in r12), ", ".join(r12))
miss3 = [n for n in r3 if not (OUT / n).is_file()] + [d for d in ("report", "report_round3") if not (OUT / d).is_dir()]
check("round-3 score files and report_round3/ are there", not miss3, f"missing: {miss3}" if miss3 else ", ".join(r3))
check("inpaint/ has meta.jsonl and masks/", (extra.INPAINT_DIR / "meta.jsonl").is_file() and (extra.INPAINT_DIR / "masks").is_dir())
say()

# ---------------------------------------------------------------- items
say("## Items")
raw_lines = sum(1 for l in open(config.ITEMS) if l.strip())
items = data.load_items()
by_id = {it["id"]: it for it in items}
kinds = Counter(it["kind"] for it in items)
check("items.jsonl has 1,332 lines: 666 present and 666 absent",
      raw_lines == 1332 and kinds == {"present": 666, "absent": 666}, f"{raw_lines} lines, {dict(kinds)}")
check("item ids are unique; present ids end in _P and absent ids in _A",
      len(by_id) == len(items) and all(it["id"].endswith("_P" if it["kind"] == "present" else "_A") for it in items))
lccns = sorted({it["lccn"] for it in items})
_claims = data.load_claims()
with_seen = sorted(r["lccn"] for r in _claims if data._seen_segments(r))
check("items cover every photo that has a Seen segment with a sam3_prompt", lccns == with_seen,
      f"{len(lccns)} photos with items; {len(_claims)} photos in claims.jsonl; "
      f"{len(_claims) - len(with_seen)} photos have no such segment and so no item")
base = {"id", "kind", "lccn", "seg_id", "x", "head", "question", "boxes", "captions", "image_width", "image_height"}
okf = all(set(it) == base | ({"answer_mentions_head"} if it["kind"] == "present" else {"borrowed_from"}) for it in items)
check("fields are as the brief lists them (present: + answer_mentions_head; absent: + borrowed_from)", okf)
capkeys = Counter(tuple(sorted(it["captions"])) for it in items)
check("captions hold none, visual, inferable, unrelated, nonvisual, answer; asserted is not stored",
      set(capkeys) == {("answer", "inferable", "none", "nonvisual", "unrelated", "visual")}, f"{dict(capkeys)}")
check("the answer caption is None for every absent item and set for every present item",
      all((it["captions"]["answer"] is None) == (it["kind"] == "absent") for it in items))
check("the none caption is the empty string", all(it["captions"]["none"] == "" for it in items))
check("absent items have boxes == []", all(it["boxes"] == [] for it in items if it["kind"] == "absent"))
nobox = sum(1 for it in items if it["kind"] == "present" and not it["boxes"])
say(f"- note: {nobox} present items have no boxes; {666 - nobox} have at least one.")
badq = [it["id"] for it in items if it["question"] != data.question(it["x"])]
check("stored question == data.question(x) for every item (run.py builds it from x; the brief says use it['question'])",
      not badq, f"{len(badq)} differ")
pres = {it["id"][:-2] for it in items if it["kind"] == "present"}
absn = {it["id"][:-2] for it in items if it["kind"] == "absent"}
check("every present item has an absent partner with _A in place of _P", pres == absn)
partner_same = all(by_id[p + "_A"]["lccn"] == by_id[p + "_P"]["lccn"] for p in pres)
check("partner is on the same photo", partner_same)
claims = data.load_claims()
check("claims.jsonl has 350 rows", len(claims) == 350, f"{len(claims)}")
regen = data.build_items(claims)  # in memory only; nothing is written (rule 4)
same = len(regen) == len(items) and all(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
                                        for a, b in zip(regen, items))
ndiff = sum(json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True) for a, b in zip(regen, items))
check("items.jsonl is exactly what data.build_items gives from claims.jsonl at this commit (compared in memory, nothing written)",
      same, f"{len(regen)} regenerated, {ndiff} differ")
for it in items:  # as scripts/run.py does
    it["captions"]["asserted"] = data.assertion(it["x"])
say()

# ---------------------------------------------------------------- images
say("## Images")
sizes, bad = {}, []
for l in lccns:
    p = config.IMG_DIR / f"{l}.jpg"
    if not p.is_file():
        bad.append((l, "missing")); continue
    with Image.open(p) as im:
        sizes[l] = im.size
        mode = im.mode
for it in items:
    if it["lccn"] in sizes and sizes[it["lccn"]] != (it["image_width"], it["image_height"]):
        bad.append((it["id"], sizes[it["lccn"]], (it["image_width"], it["image_height"])))
njpg = len(list(config.IMG_DIR.glob("*.jpg")))
check("every lccn has a JPEG whose size equals image_width x image_height", not bad,
      f"{njpg} JPEGs in data/images; {len(bad)} problems {bad[:3]}")
ws, hs = [s[0] for s in sizes.values()], [s[1] for s in sizes.values()]
say(f"- note: image sizes range {min(ws)}-{max(ws)} px wide and {min(hs)}-{max(hs)} px high; "
    f"{len(set(sizes.values()))} distinct sizes.")
say()

# ---------------------------------------------------------------- DJ's score files
say("## DJ's score files")
erase, text = jsonl(OUT / "erase.jsonl"), jsonl(OUT / "textonly.jsonl")
conds_of = lambda it: [c for c in config.CONDITIONS if it["captions"].get(c) is not None]
exp_erase = sum(len(conds_of(it)) * (3 if it["kind"] == "present" and it["boxes"] else 1) for it in items)
exp_text = sum(len(conds_of(it)) for it in items)
check("erase.jsonl has about 15,800 rows", abs(len(erase) - 15800) < 400, f"{len(erase)} rows; the items imply {exp_erase}")
check("textonly.jsonl has about 7,700 rows", abs(len(text) - 7700) < 300, f"{len(text)} rows; the items imply {exp_text}")
ek, tk = [r["key"] for r in erase], [r["key"] for r in text]
check("erase.jsonl row count equals what the items imply, with unique keys", len(erase) == exp_erase and len(set(ek)) == len(ek))
check("textonly.jsonl row count equals what the items imply, with unique keys", len(text) == exp_text and len(set(tk)) == len(tk))
fields = ["item", "kind", "lccn", "x", "wording", "cond", "variant", "key", "logodds", "logodds_capped",
          "raw_logodds", "z_yes", "z_no", "top_token", "top_is_yesno"]
LATER = ("wording", "logodds_capped")  # fields that DJ's code only started writing in round 2
core = [k for k in fields if k not in LATER]
okrow = all(all(k in r for k in core) for r in erase + text)
check("every row carries item, kind, lccn, x, cond, variant, key, logodds, raw_logodds, z_yes, z_no, top_token, top_is_yesno", okrow)
for name, rows_ in (("erase.jsonl", erase), ("textonly.jsonl", text)):
    old = [r for r in rows_ if any(k not in r for k in LATER)]
    both = sum(all(k not in r for k in LATER) for r in rows_)
    say(f"- note: {name}: {len(old)} of {len(rows_)} rows lack `wording` and `logodds_capped` ({both} lack both). "
        f"They are the rows of {sorted({r['cond'] for r in old})}; every `asserted` row has both fields: "
        f"{all(all(k in r for k in LATER) for r in rows_ if r['cond'] == 'asserted')}.")
check("erase variants are orig, erased, control; textonly variant is text; wording, where present, is exist",
      {r["variant"] for r in erase} == {"orig", "erased", "control"} and {r["variant"] for r in text} == {"text"}
      and {r.get("wording", "exist") for r in erase + text} == {"exist"})
extra_f = Counter(k for r in erase for k in r if k not in fields)
say(f"- note: other fields in erase rows: {dict(extra_f)}.")
check("key is item|cond|variant", all(r["key"] == f"{r['item']}|{r['cond']}|{r['variant']}" for r in erase + text))
check("logodds == logodds_capped on Qwen (no soft cap), in the rows that have both",
      all(r["logodds"] == r["logodds_capped"] for r in erase + text if "logodds_capped" in r))
check("raw_logodds == z_yes - z_no in every row", all(abs(r["raw_logodds"] - (r["z_yes"] - r["z_no"])) < 2e-4 for r in erase + text))
E = pd.DataFrame(erase)
T = pd.DataFrame(text)
say(f"- note: erase rows by variant {E.variant.value_counts().to_dict()}; by cond {E.cond.value_counts().to_dict()}.")
say(f"- note: share of erase rows whose top token is yes/no: {E.top_is_yesno.mean():.4f}.")
r3n = {n: sum(1 for _ in open(OUT / n)) for n in r3 if (OUT / n).is_file()}
say(f"- note: round-3 row counts {r3n}.")
say()

# ---------------------------------------------------------------- matched set
say("## Matched set")
matched = extra.matched(items)
mids = sorted(it["id"] for it in matched)
mph = {it["lccn"] for it in matched}
check("the matched set has 208 items from 78 photos", len(matched) == 208 and len(mph) == 78, f"{len(matched)} items, {len(mph)} photos")
ekeys = set(ek)
need_keys = [f"{i}|{c}|{v}" for i in mids for c in config.CONDITIONS for v in ("orig", "erased", "control")]
check("every matched item has an erase row for all 7 captions x orig/erased/control",
      all(k in ekeys for k in need_keys), f"{sum(k in ekeys for k in need_keys)} of {len(need_keys)}")
tkeys = set(tk)
check("every matched item has a text-only row for all 7 captions", all(f"{i}|{c}|text" in tkeys for i in mids for c in config.CONDITIONS))
pcond = Counter(c for i in mids for c in conds_of(by_id[i[:-2] + "_A"]))
say(f"- note: captions available to the 208 absent partners: {dict(pcond)}.")
say()

# ---------------------------------------------------------------- control boxes
say("## Control boxes")
withbox = [it for it in items if it["kind"] == "present" and it["boxes"]]
crow = {r["item"]: r for r in erase if r["variant"] == "control" and r["cond"] == "none"}
nbad = 0
for it in withbox:
    ctrl, ov = perturb.control_boxes(it["boxes"], seed=f"{config.SEED}:{it['id']}")
    r = crow.get(it["id"])
    if r is None or r["control_boxes"] != ctrl or abs(r["control_overlap"] - round(ov, 4)) > 1e-9:
        nbad += 1
check("perturb.control_boxes(boxes, seed='0:<id>') reproduces control_boxes and control_overlap in DJ's erase rows",
      nbad == 0, f"{len(withbox) - nbad} of {len(withbox)} present items with boxes agree")
ovm = [crow[i]["control_overlap"] for i in mids]
say(f"- note: on the matched set, control_overlap > 0 for {sum(o > 0 for o in ovm)} items (max {max(ovm):.3f}).")
say()

# ---------------------------------------------------------------- inpaint
say("## Inpainted images")
pngs = sorted(p.name for p in extra.INPAINT_DIR.glob("*.png"))
main_ids = sorted(n[:-4] for n in pngs if not n.endswith("_ctrl.png"))
ctrl_ids = sorted(n[:-9] for n in pngs if n.endswith("_ctrl.png"))
check("inpaint/ holds 208 <item>.png and 208 <item>_ctrl.png, for exactly the matched items",
      main_ids == mids and ctrl_ids == mids, f"{len(main_ids)} and {len(ctrl_ids)}")
badsz = []
for i in main_ids:
    for suf in ("", "_ctrl"):
        with Image.open(extra.INPAINT_DIR / f"{i}{suf}.png") as im:
            if i in by_id and im.size != sizes[by_id[i]["lccn"]]:
                badsz.append((i + suf, im.size, sizes[by_id[i]["lccn"]]))
check("each inpainted image has the same pixel size as its photo", not badsz, f"{len(badsz)} differ {badsz[:2]}")
nmask = len(list((extra.INPAINT_DIR / "masks").glob("*")))
nmeta = len(jsonl(extra.INPAINT_DIR / "meta.jsonl"))
say(f"- note: masks/ has {nmask} files; meta.jsonl has {nmeta} lines.")
say()

# ---------------------------------------------------------------- hard absent
say("## Hard absent items")
hard = extra.load_jsonl(extra.HARD_ABSENT)
src = Counter(h["source"] for h in hard)
check("hard_absent.jsonl has 167 lines: 148 named and 19 pushed",
      len(hard) == 167 and src == {"named": 148, "pushed": 19}, f"{len(hard)} lines, {dict(src)}")
hbase = {"id", "kind", "source", "lccn", "x", "head", "boxes", "captions"}
hextra = Counter((h["source"], tuple(sorted(set(h) - hbase))) for h in hard)
check("fields are id, kind, source, lccn, x, head, boxes, captions (pushed items also carry text_shift); "
      "kind is absent; boxes empty; no question",
      all(hbase <= set(h) and set(h) - hbase <= {"text_shift"} and "question" not in h and h["kind"] == "absent"
          and h["boxes"] == [] for h in hard), f"extra fields by source: {dict(hextra)}")
hk = Counter((h["source"], tuple(sorted(k for k, v in h["captions"].items() if v is not None))) for h in hard)
check("captions: none and full for all, plus naming for named items",
      set(hk) == {("named", ("full", "naming", "none")), ("pushed", ("full", "none"))}, f"{dict(hk)}")
check("every hard absent item's photo is in data/images", all((config.IMG_DIR / f"{h['lccn']}.jpg").is_file() for h in hard),
      f"{len({h['lccn'] for h in hard})} photos, {len({h['lccn'] for h in hard} - set(lccns))} of them without any item in items.jsonl")
check("hard absent ids are unique and none collides with an item id", len({h["id"] for h in hard}) == len(hard)
      and not ({h["id"] for h in hard} & set(by_id)))
if (OUT / "hardabsent.jsonl").is_file():
    H = pd.DataFrame(jsonl(OUT / "hardabsent.jsonl"))
    say(f"- note: DJ's hardabsent.jsonl has {len(H)} rows; by cond {H.cond.value_counts().to_dict()}.")
say()

# ---------------------------------------------------------------- eye checks
say("## Eye-check verdicts (repo, `eyecheck/`)")
c1, d1 = tsv("c1_verdicts.tsv"), tsv("d1_verdicts.tsv")
c1c, d1c = Counter(r["verdict"] for r in c1), Counter(r["another_x_outside"] for r in d1)
check("c1: 216 absent items; absent 98, ambiguous 85, present 33",
      len(c1) == 216 and c1c == {"absent": 98, "ambiguous": 85, "present": 33}
      and all(by_id.get(r["id"], {}).get("kind") == "absent" for r in c1), f"{dict(c1c)}")
check("d1: 78 items, all in the matched set; yes 55, no 14, unclear 9",
      len(d1) == 78 and d1c == {"yes": 55, "no": 14, "unclear": 9} and all(r["id"] in set(mids) for r in d1), f"{dict(d1c)}")
iv, iy = tsv("inpaint_verdicts.tsv"), tsv("inpaint_yes_verdicts.tsv")
check("inpaint verdicts: 24 and 30 items, all in the matched set",
      len(iv) == 24 and len(iy) == 30 and all(r["id"] in set(mids) for r in iv + iy),
      f"{dict(Counter(r['verdict'] for r in iv))}; {dict(Counter(r['verdict'] for r in iy))}")
failset = {r["id"] for r in iv + iy if r["verdict"] in ("still_visible", "partial", "failed", "whole-frame")}
say(f"- note: {len(failset)} matched items count as failed inpainting under DJ's rule (analyze_round3.py:242).")
hv = tsv("hard_absent_verdicts.tsv")
hvc = Counter(r["verdict"] for r in hv)
check("hard_absent verdicts: 374 candidates, 167 absent", len(hv) == 374 and hvc["absent"] == 167, f"{dict(hvc)}")
c1v = {r["id"]: r["verdict"] for r in c1}
d1v = {r["id"]: r["another_x_outside"] for r in d1}
pc = Counter(c1v.get(i[:-2] + "_A", "unchecked") for i in mids)
dc = Counter(d1v.get(i, "unchecked") for i in mids)
say(f"- note: c1 verdict of the 208 absent partners: {dict(pc)}.")
say(f"- note: d1 flag of the 208 matched present items: {dict(dc)}.")
say()

# ---------------------------------------------------------------- DJ's table, recomputed
say("## DJ's main table, recomputed from his files (matched set, mean log-odds)")
BRIEF = {  # brief section 4: original, object blurred, drop, control drop, text-only present, text-only absent
    "none": (8.8, -5.1, 13.9, 2.5, -3.9, -4.0), "visual": (6.5, -5.2, 11.7, 2.0, -5.9, -13.3),
    "inferable": (6.6, -5.4, 11.9, 2.0, -5.0, -11.2), "nonvisual": (7.7, -4.2, 11.9, 1.9, -4.3, -12.3),
    "unrelated": (3.8, -7.4, 11.2, 2.1, -12.6, -12.6), "answer": (13.8, 1.2, 12.6, 1.6, 17.3, None),
    "asserted": (13.5, 0.9, 12.5, None, None, None),
}
Em = E[E.item.isin(mids)].pivot_table(index=["item", "cond"], columns="variant", values="logodds").reset_index()
Tp = T[T.kind == "present"].groupby("cond").logodds.mean()
Ta = T[T.kind == "absent"].groupby("cond").logodds.mean()
Tpm = T[T.item.isin(mids)].groupby("cond").logodds.mean()
Tam = T[T.item.isin([i[:-2] + "_A" for i in mids])].groupby("cond").logodds.mean()
say()
say("| cond | original | blurred | drop | control drop | text-only present / absent, all items | text-only, matched and partners | brief |")
say("|---|---|---|---|---|---|---|---|")
worst, worst_txt_all, worst_txt_m = 0.0, 0.0, 0.0
for c in ["none", "visual", "inferable", "nonvisual", "unrelated", "answer", "asserted"]:
    g = Em[Em.cond == c]
    mine = (g.orig.mean(), g.erased.mean(), (g.orig - g.erased).mean(), (g.orig - g.control).mean())
    b = BRIEF[c]
    worst = max([worst] + [abs(m - v) for m, v in zip(mine, b[:4]) if v is not None])
    for ref, mp, ma, which in ((b, Tp, Ta, "all"), (b, Tpm, Tam, "m")):
        d = max([0.0] + [abs(x.get(c, np.nan) - v) for x, v in ((mp, ref[4]), (ma, ref[5])) if v is not None])
        if which == "all":
            worst_txt_all = max(worst_txt_all, d)
        else:
            worst_txt_m = max(worst_txt_m, d)
    f = lambda v: "n/a" if v is None or pd.isna(v) else f"{v:+.2f}"
    say(f"| `{c}` | {f(mine[0])} | {f(mine[1])} | {f(mine[2])} | {f(mine[3])} | {f(Tp.get(c))} / {f(Ta.get(c))} | "
        f"{f(Tpm.get(c))} / {f(Tam.get(c))} | {' / '.join('n/a' if v is None else f'{v:+.1f}' for v in b)} |")
say()
check("original, blurred, drop and control drop match the brief's table to the printed decimal", worst < 0.06, f"largest gap {worst:.3f}")
check("the brief's text-only column matches DJ's files, on all items or on the matched set", min(worst_txt_all, worst_txt_m) < 0.06,
      f"largest gap on all 666 + 666 items {worst_txt_all:.3f}; on the 208 matched items and their partners {worst_txt_m:.3f}")
say(f"- note: the brief's table header says 'matched items'; its text-only column equals the "
    f"{'ALL-items' if worst_txt_all < 0.06 else 'matched-set'} means"
    f"{' and not the matched-set means' if worst_txt_all < 0.06 and worst_txt_m >= 0.06 else ''}.")
g = Em[Em.cond == "none"]
say(f"- note: still yes after the blur, matched set: none {(g.erased > 0).mean():.3f}, "
    f"answer {(Em[Em.cond == 'answer'].erased > 0).mean():.3f} (brief: 28% and 53%).")
say()

# ---------------------------------------------------------------- parity items (R0 step 5)
par = mids[:20]
(REPO / "internals" / "parity_items.txt").write_text("\n".join(par) + "\n")
say("## Parity items")
say(f"- wrote `internals/parity_items.txt`: the first 20 matched ids in sorted order, from {len({by_id[i]['lccn'] for i in par})} photos.")
pk = [f"{i}|{c}|{v}" for i in par for c in ("none", "nonvisual", "answer") for v in ("orig", "erased")]
check("all 120 parity keys exist in erase.jsonl", all(k in ekeys for k in pk), f"{sum(k in ekeys for k in pk)} of {len(pk)}")
say()
say(f"**{'ALL CHECKS PASS' if not fails else str(len(fails)) + ' CHECK(S) FAILED: ' + '; '.join(fails)}**")
(REPO / "internals" / "report").mkdir(parents=True, exist_ok=True)
(REPO / "internals" / "report" / "download_checks.md").write_text("\n".join(lines) + "\n")
assert not fails, fails
