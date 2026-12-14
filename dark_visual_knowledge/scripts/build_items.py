"""Assemble the dark-visual-knowledge units and photo-level splits (CPU, seconds).

Writes data/splits.json (lccn -> train/val/test) and data/units.jsonl, one row per forward pass:
  uid, item, source, lccn, x, variant, cond, caption, boxes, split, flags...

Sources
  natural_named    eye-confirmed absent X named by the photo's own caption (RESULTS.md section E)
  natural_pushed   eye-confirmed absent X that the caption pushed most in text-only runs (n=19)
  erased           present X (one per Seen segment, with boxes): original and blurred-away image;
                   the 208 matched items also get grey fill and SAM3+LaMa inpainting
  constructed      borrowed absent X (round 1-2) with the false caption "There is a X."
Variants: orig, blur (object erased), control (a random same-size region blurred: present X stays
present; absent X stays absent), grey, inpaint. The control variant puts blur artifacts in both
probe classes, so the probe cannot learn "something was blurred".
Conditions
  none, full (photo caption), naming (sentence naming X), nonvisual (Tier C, X not mentioned),
  fillerfull (neutral filler cut to the full caption's token length; built per model at run time),
  asserted ("There is a X."), answer (the Seen sentence X came from; names X, true when present).
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, VLMCTX, config, data, extra  # noqa: E402
from vlm_context import perturb  # noqa: E402

SEED = 0


def verdicts(name, col="verdict"):
    p = VLMCTX / "eyecheck" / f"{name}_verdicts.tsv"
    with open(p) as f:
        r = csv.DictReader(f, delimiter="\t")
        key = [c for c in r.fieldnames if c not in ("id", "note")][0]
        return {row["id"]: row[key] for row in r}


def main():
    items = data.load_items()
    claims = {r["lccn"]: r for r in data.load_claims()}
    hard = extra.load_jsonl(extra.HARD_ABSENT)

    lccns = sorted(claims)
    rng = random.Random(SEED)
    rng.shuffle(lccns)
    n = len(lccns)
    splits = {l: ("train" if i < 0.6 * n else "val" if i < 0.8 * n else "test") for i, l in enumerate(lccns)}
    (DVK / "data").mkdir(exist_ok=True)
    json.dump(dict(seed=SEED, rule="photos shuffled with random.Random(0); first 60% train, next 20% val, rest test",
                   splits=splits), open(DVK / "data" / "splits.json", "w"), indent=0)

    c1, d1 = verdicts("c1"), verdicts("d1")
    inp_fail = {k for nm in ("inpaint", "inpaint_yes") for k, v in verdicts(nm).items()
                if v in ("still_visible", "partial", "failed", "whole-frame")}
    inp_still = {k for k, v in verdicts("inpaint_yes").items() if v == "still_visible"}
    inp_still |= {k for k, v in verdicts("inpaint").items() if v in ("failed", "whole-frame")}
    matched = {it["id"] for it in extra.matched(items)}

    units = []
    items_by_id = {it["id"]: it for it in items}

    def add(it_id, source, lccn, x, variant, cond, caption, boxes=(), **flags):
        if caption is None:
            return
        units.append(dict(uid=f"{it_id}|{variant}|{cond}", item=it_id, source=source, lccn=lccn, x=x,
                          question=data.question(x), variant=variant, cond=cond, caption=caption,
                          boxes=list(boxes), split=splits[lccn], **flags))

    # natural absent (section E)
    for it in hard:
        rec = claims[it["lccn"]]
        forms = data.noun_forms(data.head_noun(it["x"]))
        nv = data._join([s["text"] for s in rec["segments"] if s["tier"] == "C" and not data.mentions(s["text"], forms)])
        src = "natural_" + it["source"]
        for c in ("none", "full", "naming"):
            add(it["id"], src, it["lccn"], it["x"], "orig", c, it["captions"].get(c))
        add(it["id"], src, it["lccn"], it["x"], "orig", "nonvisual", nv)
        add(it["id"], src, it["lccn"], it["x"], "orig", "fillerfull", "FILLER:full")

    # erased present items
    for it in items:
        if it["kind"] != "present" or not it["boxes"]:
            continue
        m = it["id"] in matched
        fl = dict(matched=m, d1=d1.get(it["id"], "unchecked"), inp_fail=it["id"] in inp_fail,
                  inp_still_visible=it["id"] in inp_still,
                  clean=m and d1.get(it["id"]) != "yes" and it["id"] not in inp_fail,
                  box_area=round(min(1.0, sum((b[2] - b[0]) * (b[3] - b[1]) for b in it["boxes"])), 4))
        caps = dict(none="", asserted=data.assertion(it["x"]), answer=it["captions"].get("answer"))
        ctrl, _ = perturb.control_boxes(it["boxes"], seed=f"{config.SEED}:{it['id']}")  # same as vlm_context
        variants = ["orig", "blur", "control"] + (["grey", "inpaint"] if m else [])
        for v in variants:
            for c, cap in caps.items():
                if v in ("grey", "inpaint", "control") and c == "answer":
                    continue
                add(it["id"], "erased", it["lccn"], it["x"], v, c, cap, it["boxes"], ctrl_boxes=ctrl, **fl)

    # constructed: borrowed absent X + false caption
    for it in items:
        if it["kind"] != "absent":
            continue
        fl = dict(c1=c1.get(it["id"], "unchecked"))
        partner = items_by_id.get(it["id"][:-2] + "_P")
        ctrl, _ = perturb.control_boxes(partner["boxes"] if partner and partner["boxes"] else [[0.35, 0.35, 0.65, 0.65]],
                                        seed=f"{config.SEED}:{it['id']}")
        add(it["id"], "constructed", it["lccn"], it["x"], "orig", "none", "", **fl)
        add(it["id"], "constructed", it["lccn"], it["x"], "control", "none", "", ctrl_boxes=ctrl, **fl)
        add(it["id"], "constructed", it["lccn"], it["x"], "orig", "asserted", data.assertion(it["x"]), **fl)

    with open(DVK / "data" / "units.jsonl", "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    print(len(units), "units")
    print(Counter((u["source"], u["variant"], u["cond"]) for u in units))
    print(Counter(splits.values()))
    print("items per source/split:", Counter((u["source"], u["split"]) for u in units if u["cond"] == "none" and u["variant"] == "orig"))


if __name__ == "__main__":
    main()
