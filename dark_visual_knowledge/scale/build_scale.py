"""Scaled DVK units from the SAM3-verified labelled set (HF rev ba6216f, 3,350 photos). CPU, seconds.

Items: vlm_context data.build_items(records, seed 0) on all records (present = Tier A segment with a
sam3_prompt; absent partner = X borrowed from another photo). Items of segments in
sam3_disputed_segments are dropped (present and its absent partner). No blur / control / grey /
inpaint variants: every unit uses the original photo.
Units: present orig {none, asserted, answer}; absent orig {none, asserted}.
Splits: photos shuffled with random.Random(0), 60/20/20 (new; the 350 original photos are re-split).
Writes data/scale/{items.jsonl, units.jsonl, splits.json, absent_check_in.jsonl}.
absent_ok (borrowed X not visible per SAM3) is added later by scale/absent_check.py.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path.home() / "vlm_context" / "src"))
from vlm_context import data  # noqa: E402

OUT = D / "data" / "scale"
SEED = 0


def main():
    recs = [json.loads(l) for l in open(OUT / "claims_ba6216f.jsonl", encoding="utf-8")]
    disputed = {(r["lccn"], s) for r in recs for s in r["sam3_disputed_segments"]}
    cat = {(r["lccn"], s["id"]): s["sam3_check"]["category"] for r in recs for s in r["segments"] if s.get("sam3_check")}
    batch = {r["lccn"]: r["annotation_batch"] for r in recs}
    items = data.build_items(recs, seed=SEED)
    n0 = len(items)
    items = [it for it in items if (it["lccn"], it["seg_id"]) not in disputed]
    for it in items:
        it["sam3_cat"] = cat[(it["lccn"], it["seg_id"])] if it["kind"] == "present" else None
        it["verified"] = it["sam3_cat"] in ("confirmed", "confirmed_weak", "person_box") if it["kind"] == "present" else None
        it["batch"] = batch[it["lccn"]]
    lccns = sorted({r["lccn"] for r in recs})
    rng = random.Random(SEED)
    rng.shuffle(lccns)
    n = len(lccns)
    splits = {l: ("train" if i < 0.6 * n else "val" if i < 0.8 * n else "test") for i, l in enumerate(lccns)}
    json.dump(dict(seed=SEED, rule="3,350 photos shuffled with random.Random(0); 60/20/20", splits=splits),
              open(OUT / "splits.json", "w"), indent=0)
    with open(OUT / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    units = []
    for it in items:
        caps = dict(none="", asserted=data.assertion(it["x"]))
        if it["kind"] == "present":
            caps["answer"] = it["captions"]["answer"]
        for c, cap in caps.items():
            if cap is None:
                continue
            units.append(dict(uid=f"{it['id']}|orig|{c}", item=it["id"], kind=it["kind"], lccn=it["lccn"], x=it["x"],
                              question=data.question(it["x"]), variant="orig", cond=c, caption=cap, boxes=it["boxes"],
                              split=splits[it["lccn"]], batch=it["batch"], verified=it["verified"], sam3_cat=it["sam3_cat"]))
    with open(OUT / "units.jsonl", "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    with open(OUT / "absent_check_in.jsonl", "w") as f:
        for it in items:
            if it["kind"] == "absent":
                f.write(json.dumps(dict(item=it["id"], lccn=it["lccn"], x=it["x"], head=it["head"])) + "\n")
        # calibration: the original study's eye-checked borrowed X (c1 verdicts)
        old = {json.loads(l)["id"]: json.loads(l) for l in open("/insomnia001/depts/free/users/dp3449/vlm_context/data/items.jsonl")}
        for l in list(open(Path.home() / "vlm_context/eyecheck/c1_verdicts.tsv"))[1:]:
            iid, v = l.split("\t")[:2]
            it = old[iid]
            f.write(json.dumps(dict(item="c1cal:" + iid, lccn=it["lccn"], x=it["x"], head=it["head"], c1=v)) + "\n")
    print("items", n0, "->", len(items), "after dropping disputed;", Counter(it["kind"] for it in items))
    print("units", len(units), Counter((u["kind"], u["cond"]) for u in units))
    print("photos per split", Counter(splits.values()))
    print("present items per split", Counter(splits[it["lccn"]] for it in items if it["kind"] == "present"))
    print("present verified", Counter(it["verified"] for it in items if it["kind"] == "present"))


if __name__ == "__main__":
    main()
