"""V1 Stage 2: the COCO items (section 7 of internals/V1_BRIEF.md). CPU only.

    sbatch --mem=16G internals/slurm/cpu_py.sh -I -B -u internals/scripts/v1_coco_items.py

Reads ~/vlm_context_data/coco and internals/data/coco_synonyms.json. Writes, all with seed 0:
  internals/data/coco_items.jsonl          1,000 present and 1,000 absent items, one pair per image, in the order drawn
  internals/data/coco_s400.json            the 400 present items of Stage 4
  internals/data/coco_flow.csv             the count after every rule
  internals/data/coco_build_report.md      the same, with counts per category, caption, control set and grid
  internals/report/v1/coco_boxes_check.jpg 20 random present items with their boxes (red) and control boxes (dashed blue)

No model is loaded and no score is read. The token grid comes from the processor of the 4B model.
"""
import collections
import csv
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
sys.path.insert(0, str(REPO / "internals" / "scripts"))
import base as B  # noqa: E402
import v1_data as V  # noqa: E402
from v1_audit_pack import boxed  # noqa: E402
from v1_coco_synonyms import OUT as SYN, Matcher  # noqa: E402
from vlm_context import data  # noqa: E402

SEED, N_IMAGES, CAPS, N_MIN, N_S400 = 0, 1000, (40, 60), 800, 400
AREA, EACH, TOKENS_MIN, TOKENS_SHARE, MAX_INST = (0.02, 0.30), 0.005, 4, 0.40, 3


def load_coco():
    ann = V.COCO_DIR / "annotations"
    inst, caps = json.loads((ann / "instances_val2017.json").read_text()), json.loads((ann / "captions_val2017.json").read_text())
    cats = {c["id"]: (c["name"], c["supercategory"]) for c in inst["categories"]}
    size = {i["id"]: (i["width"], i["height"]) for i in inst["images"]}
    boxes = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in inst["annotations"]:
        boxes[a["image_id"]][a["category_id"]].append((a["bbox"], a["iscrowd"]))
    text = collections.defaultdict(list)
    for a in sorted(caps["annotations"], key=lambda a: a["id"]):
        text[a["image_id"]].append(" ".join(a["caption"].split()))
    return cats, size, boxes, text


def main():
    B.require_free_space()
    import harness as H
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    h = H.load_processor_only()
    ip, f = h.processor.image_processor, h.patch * h.merge

    def grid(w, hgt):
        a, b = smart_resize(hgt, w, factor=f, min_pixels=ip.size["shortest_edge"], max_pixels=ip.size["longest_edge"])
        return a // f, b // f

    table = json.loads(SYN.read_text())
    m = Matcher(table)
    cats, size, boxes, text = load_coco()
    assert [c[0] for c in cats.values()] == list(table["categories"])
    xname = {c: table["categories"][n]["x"] for c, (n, _) in cats.items()}
    cid = {n: c for c, (n, _) in cats.items()}
    person = cid["person"]
    named = {i: [m.names(t) for t in ts] for i, ts in text.items()}      # what each caption names
    near = {i: [m.near(t) for t in ts] for i, ts in text.items()}        # what it names or may refer to
    images = sorted(size)
    together = collections.Counter()                                     # images that hold both categories
    for i in images:
        for a in boxes[i]:
            for b in boxes[i]:
                together[a, b] += 1
    flow = [("images in val2017", len(images), ""), ("with an annotated object", sum(bool(boxes[i]) for i in images), "")]

    # ---- present candidates
    steps, cand = collections.Counter(), collections.defaultdict(list)
    step_images = collections.defaultdict(set)
    for i in images:
        W, Hgt = size[i]
        for c, anns in sorted(boxes[i].items()):
            def ok(name, test):
                if test:
                    steps[name] += 1
                    step_images[name].add(i)
                return test
            if not ok("image and category pairs, category not person", c != person):
                continue
            if not ok("1. no crowd annotation of the category", all(k == 0 for _, k in anns)):
                continue
            if not ok("2. one to three instances", len(anns) <= MAX_INST):
                continue
            bx = [[round(max(0.0, x / W), 6), round(max(0.0, y / Hgt), 6), round(min(1.0, (x + w) / W), 6), round(min(1.0, (y + g) / Hgt), 6)] for (x, y, w, g), _ in anns]
            each = [(b[2] - b[0]) * (b[3] - b[1]) for b in bx]
            if not ok("3. boxes cover 2% to 30% of the image, each at least 0.5%", AREA[0] <= B.union_area(bx) <= AREA[1] and min(each) >= EACH):
                continue
            rows, cols = grid(W, Hgt)
            n = len(B.box_tokens(bx, rows, cols))
            if ok("4. at least 4 tokens, at most 40% of the image's tokens", TOKENS_MIN <= n <= TOKENS_SHARE * rows * cols):
                cand[i].append((c, bx))
    flow += [(k, steps[k], len(step_images[k])) for k in steps]

    # ---- one present category per image, and the absent categories it allows
    pick, far, coo = {}, {}, {}
    n_zero = 0
    for i in sorted(cand):
        c, bx = random.Random(f"{SEED}:{i}:present").choice(cand[i])
        supers = {cats[k][1] for k in boxes[i]}
        silent = [k for k in cats if k != person and k not in boxes[i] and not any(cats[k][0] in s for s in near[i])]
        a = [k for k in silent if cats[k][1] not in supers]
        b = sorted((k for k in silent if cats[k][1] in supers), key=lambda k: (-together[c, k], k))
        if b and together[c, b[0]] == 0:          # nothing here ever shares an image with X
            n_zero, b = n_zero + 1, []
        if a or b:
            pick[i] = (c, bx)
            far[i] = random.Random(f"{SEED}:{i}:far").choice(a) if a else None
            coo[i] = b[0] if b else None
    flow += [("images with a present item", "", len(cand)), ("images with a present and an absent item", "", len(pick))]

    # ---- the draw
    order = sorted(pick)
    random.Random(SEED).shuffle(order)
    for cap in CAPS:
        count, drawn = collections.Counter(), []
        for i in order:
            if len(drawn) < N_IMAGES and count[pick[i][0]] < cap:
                count[pick[i][0]] += 1
                drawn.append(i)
        flow.append((f"drawn at random, at most {cap} present items per category", "", len(drawn)))
        if len(drawn) >= N_IMAGES:
            break
    assert len(drawn) >= N_MIN, f"STOP: {len(drawn)} images pass, under {N_MIN}"

    def foreign(i, ok, pool, rng):
        """A caption of another image, drawn at random among those that pass."""
        for _ in range(200000):
            j = rng.choice(pool)
            k = rng.randrange(len(text[j]))
            if j != i and ok(j, k):
                return text[j][k], j
        raise AssertionError(f"no caption found for image {i}")

    items, turn, phrase = [], 0, collections.Counter()
    names_of = {c: [(j, k) for j in images for k, s in enumerate(named[j]) if cats[c][0] in s] for c in cats}
    for i in drawn:
        W, Hgt = size[i]
        c, bx = pick[i]
        x, cname = xname[c], cats[c][0]
        kinds = ["far", "cooccur"]
        if far[i] is not None and coo[i] is not None:
            kind, turn = kinds[turn % 2], turn + 1
        else:
            kind = "far" if far[i] is not None else "cooccur"
        a = far[i] if kind == "far" else coo[i]
        xa, aname = xname[a], cats[a][0]
        base = dict(lccn=str(i), image_width=W, image_height=Hgt)
        k_names = next((k for k, s in enumerate(named[i]) if cname in s), None)
        k_silent = next((k for k, s in enumerate(near[i]) if cname not in s), None)
        here = {cats[k][0] for k in boxes[i]} | {cname}
        other, j = foreign(i, lambda j, k: not (near[j][k] & here), drawn, random.Random(f"{SEED}:{i}:other_image"))
        literal = None
        if k_names is not None:
            literal = next(w for w, kind in m.hits(text[i][k_names])[cname] if kind == "names")
            phrase[cname, literal] += 1
        items.append(dict(
            id=f"{i}_P", kind="present", **base, x=x, head=data.head_noun(x), question=data.question(x), boxes=bx,
            captions=dict(none="", human_names=None if k_names is None else text[i][k_names], human_silent=None if k_silent is None else text[i][k_silent],
                          other_image=other, asserted=data.assertion(x), negated=V.negation(x), mention=V.mention(x)),
            category=cname, category_id=c, n_instances=len(bx), absent_kind=None, named_as=literal, other_image_from=str(j)))
        jn, kn = random.Random(f"{SEED}:{i}:other_names").choice([p for p in names_of[a] if p[0] != i])
        items.append(dict(
            id=f"{i}_A", kind="absent", **base, x=xa, head=data.head_noun(xa), question=data.question(xa), boxes=[],
            captions=dict(none="", human_any=text[i][0], other_names=text[jn][kn], asserted=data.assertion(xa), negated=V.negation(xa), mention=V.mention(xa)),
            category=aname, category_id=a, n_instances=0, absent_kind=kind, shares_images=together[c, a], other_names_from=str(jn)))

    # ---- checks on the finished items
    P, A = items[::2], items[1::2]
    assert len(P) == len(A) == len(drawn) and len({p["id"] for p in P}) == len(P)
    for p, a in zip(P, A):
        i = int(p["lccn"])
        assert a["lccn"] == p["lccn"] and a["category_id"] not in boxes[i] and all(a["category"] not in m.near(t) for t in text[i])
        assert (a["absent_kind"] == "far") == (cats[a["category_id"]][1] not in {cats[k][1] for k in boxes[i]})
        q = p["captions"]
        assert q["human_names"] is None or p["category"] in m.names(q["human_names"])
        assert q["human_silent"] is None or p["category"] not in m.near(q["human_silent"])
        assert not m.near(q["other_image"]) & ({cats[k][0] for k in boxes[i]} | {p["category"]}) and a["category"] in m.names(a["captions"]["other_names"])
        assert all(0 <= v <= 1 for b in p["boxes"] for v in b)
    grids, valid, ctrl1, sizes = collections.Counter(), collections.Counter(), 0, []
    sets_of = {}
    with ThreadPoolExecutor(16) as pool:                        # the filesystem can take a second per file
        files = list(pool.map(lambda p: (V.COCO_DIR / "val2017" / f"{int(p['lccn']):012d}.jpg").read_bytes(), P))
    print(f"read {len(files)} photos", flush=True)
    for p, blob in zip(P, files):
        with Image.open(io.BytesIO(blob)) as im:
            assert im.size == (p["image_width"], p["image_height"]), p["id"]
            g = [int(v) for v in ip(images=[im.convert("RGB")], return_tensors="pt")["image_grid_thw"][0]]
        rows, cols = g[1] // h.merge, g[2] // h.merge
        assert (rows, cols) == grid(p["image_width"], p["image_height"]), p["id"]
        s = sets_of[p["id"]] = B.control_sets(p, rows, cols)
        grids[rows, cols] += 1
        valid[s["n_valid_controls"]] += 1
        ctrl1 += s["ctrl1"]["valid"]
        sizes.append((s["n_evidence_tokens"], s["n_evidence_tokens"] / (rows * cols), s["box_area"], rows * cols))
        assert TOKENS_MIN <= s["n_evidence_tokens"] <= TOKENS_SHARE * rows * cols
    ids = [p["id"] for p in P]
    random.Random(SEED).shuffle(ids)
    s400 = ids[:N_S400]

    V.DATA.mkdir(parents=True, exist_ok=True)
    with open(V.COCO_ITEMS, "w") as fo:
        fo.writelines(json.dumps(it) + "\n" for it in items)
    V.S400.write_text(json.dumps(dict(rule="the first 400 present items of a shuffle with seed 0, in shuffled order", items=s400), indent=0) + "\n")
    flow += [("present items", len(P), len(drawn)), ("absent items", len(A), len(drawn))]
    with open(V.DATA / "coco_flow.csv", "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerows([("step", "pairs_or_items", "images")] + flow)
    V.load("coco")                                              # the loader's own checks

    # ---- report
    md = lambda head, rows: "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]) + "\n"  # noqa: E731
    kinds = collections.Counter(a["absent_kind"] for a in A)
    both = sum(far[i] is not None and coo[i] is not None for i in drawn)
    cp, cf, cc = (collections.Counter(z["category"] for z in it) for it in (P, [a for a in A if a["absent_kind"] == "far"], [a for a in A if a["absent_kind"] == "cooccur"]))
    nm = collections.Counter(p["category"] for p in P if p["captions"]["human_names"])
    q = lambda v: " / ".join(f"{z:.3g}" for z in np.percentile(v, [0, 25, 50, 75, 100]))  # noqa: E731
    lit = sum(n for (c, w), n in phrase.items() if w in (c, xname[cid[c]], c + "s", c + "es", xname[cid[c]] + "s"))
    sz = np.array(sizes, dtype=float)
    out = ["# COCO items: build report", "", "Script: `internals/scripts/v1_coco_items.py`, seed 0. Source: COCO val2017, instance boxes and captions made by people. No model output is used.", "",
           "## Count after every rule", "", md(["Step", "Pairs or items", "Images"], flow),
           "## The items", "", md(["What", "Value"], [
               ["present items, absent items, images", f"{len(P)}, {len(A)}, {len(drawn)}"],
               ["absent kind", f"far {kinds['far']}, cooccur {kinds['cooccur']}; both were possible on {both} images and alternate there"],
               ["images where no same-supercategory candidate ever shares an image with X (treated as no `cooccur` candidate)", f"{n_zero} of {len(cand)}"],
               ["images shared by X and the `cooccur` object in val2017, min / quartiles / max", q([a["shares_images"] for a in A if a["absent_kind"] == "cooccur"])],
               ["instances of X per item", ", ".join(f"{k}: {v}" for k, v in sorted(collections.Counter(p["n_instances"] for p in P).items()))],
               ["valid control sets per item", ", ".join(f"{k}: {v}" for k, v in sorted(valid.items(), reverse=True))],
               ["control 1 valid (the grown sets need it)", ctrl1], ["tokens in E, min / quartiles / max", q(sz[:, 0])], ["E as a share of the image's tokens", q(sz[:, 1])],
               ["union of the boxes as a share of the image", q(sz[:, 2])], ["tokens per image", q(sz[:, 3])],
               ["grids (rows x columns)", ", ".join(f"{r} x {c}: {n}" for (r, c), n in grids.most_common(6)) + f"; {len(grids)} shapes"],
               ["grid computed from the image size against the processor's own", f"equal on {len(P)} of {len(P)} images"],
               ["S400", f"{len(s400)} items, `internals/data/coco_s400.json`"]]),
           "## Captions", "", md(["Kind", "Caption", "Items that have it"], [[k, f"`{c}`", sum(it["captions"][c] is not None for it in g)] for k, g in (("present", P), ("absent", A)) for c in g[0]["captions"]]),
           f"- `human_names`: the phrase that names X is the category's own name (or its plural) in {lit} of {sum(nm.values())} captions, and a synonym in the rest.",
           "- `human_silent`: no phrase that names X, may refer to it or implies it (`names` and `maybe` in `internals/data/coco_synonyms.json`; \"skier\" is not silent on skis).",
           "- `asserted`, `negated`, `mention`: " + " ".join(f"\"{P[0]['captions'][c]}\"" for c in ("asserted", "negated", "mention")), "",
           "## Per category", "", md(["Category", "X in the question", "Present", "with `human_names`", "Absent, far", "Absent, cooccur"],
                                     [[n, xname[c], cp[n], nm[n], cf[n], cc[n]] for c, (n, _) in cats.items() if c != person]),
           "## Notes", "",
           "- COCO's `tv` includes computer monitors, `dining table` most tables, `remote` game controllers, `cup` mugs and glasses, `oven` stoves. X in the question is the category name, so some present items ask about a narrower word than the label.",
           "- COCO's labels miss some objects. Captions name an unannotated object in some images, so an object is used as absent only if no caption names it or may refer to it.",
           "- The images carry the licences of their Flickr owners (listed in the instances file)."]
    (V.DATA / "coco_build_report.md").write_text("\n".join(out).rstrip() + "\n")

    # ---- 20 random present items, drawn
    W0, H0, tiles = 400, 330, []
    for p in random.Random(SEED).sample(P, 20):
        im = Image.open(V.COCO_DIR / "val2017" / f"{int(p['lccn']):012d}.jpg").convert("RGB")
        s = min(W0 / im.width, (H0 - 30) / im.height)
        pic, _ = boxed(im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS), p, sets_of[p["id"]])
        t = Image.new("RGB", (W0, H0), "white")
        t.paste(pic, (0, 26))
        ImageDraw.Draw(t).text((4, 6), f"{p['lccn']}  {p['x']}  ({p['n_instances']})", fill=(0, 0, 0))
        tiles.append(t)
    sheet = Image.new("RGB", (5 * W0 + 40, 4 * H0 + 30), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 5) * (W0 + 10), (k // 5) * (H0 + 10)))
    fig = B.REPORT / "v1" / "coco_boxes_check.jpg"
    fig.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(fig, quality=85)
    print((V.DATA / "coco_build_report.md").read_text())
    print(f"{V.COCO_ITEMS}: {V.COCO_ITEMS.stat().st_size / 1e6:.2f} MB; {fig}: {fig.stat().st_size / 1e3:.0f} kB")
    assert len(P) == N_IMAGES, f"only {len(P)} images: the brief asks for {N_IMAGES} and stops under {N_MIN}"
    print("COCO ITEMS OK")


if __name__ == "__main__":
    main()
