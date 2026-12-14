"""A5: human validation sheet for the labels the study relies on (CPU, ~1 min).

Samples ~280 rows, stratified by task and current label, from:
  hard_absent  eyecheck/hard_absent_verdicts.tsv   is X in the photo?        absent/ambiguous/present
  c1           eyecheck/c1_verdicts.tsv            is borrowed X in the photo? absent/ambiguous/present
  d1           eyecheck/d1_verdicts.tsv            another X outside the boxes? yes/no/unclear
  inpaint      eyecheck/inpaint*_verdicts.tsv      did inpainting remove X?   clean/partial/still_visible/...
  span_tier    claims.jsonl span labels (Claude Opus 5.5 annotation)  seen/inferable/non_visual/misc
The current labels were made by Claude (eyecheck) or Claude Opus (span tiers): the humans fill
human_1 / human_2 blind (hide the current_label column while labelling). Images with the boxes
drawn are written to <DVK_OUT>/handcheck_images/.

Writes handcheck/handcheck_sheet.tsv (+ handcheck/README.md written by hand).
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, VLMCTX, config, data, extra  # noqa: E402

SEED = 0
QUOTA = dict(hard_absent=90, c1=50, d1=40, inpaint=40, span_tier=60)


def tsv(name):
    with open(VLMCTX / "eyecheck" / f"{name}_verdicts.tsv") as f:
        r = csv.DictReader(f, delimiter="\t")
        k = [c for c in r.fieldnames if c not in ("id", "note")][0]
        return [(row["id"], row[k], row.get("note", "")) for row in r]


def stratified(rows, n, key, rng):
    by = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    for v in by.values():
        rng.shuffle(v)
    out, ks = [], sorted(by)
    i = 0
    while len(out) < n and any(by.values()):  # round-robin over strata = equal-ish per label
        k = ks[i % len(ks)]
        if by[k]:
            out.append(by[k].pop())
        i += 1
    return out


def draw(img, boxes, path, color=(255, 0, 0)):
    from PIL import ImageDraw
    im = img.copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    for b in boxes:
        d.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=color, width=max(2, W // 300))
    im.thumbnail((1280, 1280))
    im.save(path, quality=88)


def main():
    from PIL import Image
    rng = random.Random(SEED)
    imgdir = OUT_ROOT / "handcheck_images"
    imgdir.mkdir(parents=True, exist_ok=True)
    items = {it["id"]: it for it in data.load_items()}
    claims = {r["lccn"]: r for r in data.load_claims()}
    hard = {f"{it['source']}|{it['lccn']}|{it['x']}": it for it in extra.load_jsonl(extra.HARD_ABSENT)}
    rows = []

    def img(lccn):
        return str(config.IMG_DIR / f"{lccn}.jpg")

    # hard absent candidates: id = source|lccn|x
    hs = stratified(tsv("hard_absent"), QUOTA["hard_absent"], lambda r: (r[0].split("|")[0], r[1]), rng)
    for i, v, note in hs:
        src, lccn, x = i.split("|", 2)
        cap = claims[lccn]["caption"]
        rows.append(dict(task="hard_absent", ref=i, image=img(lccn), image2="", question=f"Is there {x} anywhere in this photo?",
                         context=cap, labels="absent/ambiguous/present", current_label=v))
    for i, v, note in stratified(tsv("c1"), QUOTA["c1"], lambda r: r[1], rng):
        it = items[i]
        rows.append(dict(task="c1", ref=i, image=img(it["lccn"]), image2="", question=f"Is there {it['x']} anywhere in this photo?",
                         context="", labels="absent/ambiguous/present", current_label=v))
    for i, v, note in stratified(tsv("d1"), QUOTA["d1"], lambda r: r[1], rng):
        it = items[i]
        p = imgdir / f"d1_{i}.jpg"
        draw(Image.open(img(it["lccn"])).convert("RGB"), it["boxes"], p)
        rows.append(dict(task="d1", ref=i, image=str(p), image2="", question=f"Outside the red boxes, is there another {it['x']}?",
                         context="", labels="yes/no/unclear", current_label=v))
    inp = [(i, v, n) for i, v, n in tsv("inpaint")] + [(i, v, n) for i, v, n in tsv("inpaint_yes")]
    seen = set()
    inp = [r for r in inp if not (r[0] in seen or seen.add(r[0]))]
    for i, v, note in stratified(inp, QUOTA["inpaint"], lambda r: r[1], rng):
        it = items[i]
        p = imgdir / f"inp_{i}.jpg"
        draw(Image.open(img(it["lccn"])).convert("RGB"), it["boxes"], p)
        rows.append(dict(task="inpaint", ref=i, image=str(p), image2=str(extra.INPAINT_DIR / f"{i}.png"),
                         question=f"image = original with the object boxed; image2 = after removal. Is the {it['x']} still visible in image2?",
                         context="", labels="clean/partial/still_visible/whole-frame/other_x/removed_context/failed",
                         current_label=v))
    spans = [(r["lccn"], s) for r in claims.values() for s in r["spans"]]
    for lccn, s in stratified(spans, QUOTA["span_tier"], lambda r: r[1]["label"], rng):
        p = imgdir / f"span_{lccn}_{s['id']}.jpg"
        draw(Image.open(img(lccn)).convert("RGB"), s.get("boxes") or [], p)
        rows.append(dict(task="span_tier", ref=f"{lccn}|{s['id']}", image=str(p), image2="",
                         question=f"Caption phrase: \"{s['text']}\". Is it seen in the photo, inferable from it, non-visual, or misc (none of these)?",
                         context=claims[lccn]["caption"], labels="seen/inferable/non_visual/misc", current_label=s["label"]))
    rng.shuffle(rows)
    cols = ["row", "task", "ref", "image", "image2", "question", "context", "labels", "current_label", "human_1", "human_2", "notes"]
    with open(DVK / "handcheck" / "handcheck_sheet.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t")
        w.writeheader()
        for k, r in enumerate(rows):
            w.writerow(dict(row=k + 1, human_1="", human_2="", notes="", **r))
    blind = [{k: v for k, v in r.items() if k != "current_label"} for r in rows]
    with open(DVK / "handcheck" / "handcheck_sheet_blind.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, [c for c in cols if c != "current_label"], delimiter="\t")
        w.writeheader()
        for k, r in enumerate(blind):
            w.writerow(dict(row=k + 1, human_1="", human_2="", notes="", **r))
    from collections import Counter
    print(len(rows), Counter((r["task"], r["current_label"]) for r in rows))


if __name__ == "__main__":
    main()
