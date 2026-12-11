"""Harder absent questions: objects the photo's own caption supports but the photo doesn't show.

  named   a noun from the object vocabulary (head nouns of all Seen sam3_prompts) that the photo's
          Inferable/Non-visual sentences name, but its Seen sentences and Seen objects don't
  pushed  an object (bare noun) seen in another photo that the photo's full caption pushes most toward yes in a
          text-only run: shift = L(full caption, no image) - L(no caption, no image), averaged
          over the scoring models

Steps
  python scripts/hard_absent.py candidates      CPU: named candidates + the text-only pool
  python scripts/hard_absent.py rank            GPU: text-only scores of the pool (VLMCTX_MODEL)
  python scripts/hard_absent.py sheets          CPU: contact sheets of the candidates to check by eye
  python scripts/hard_absent.py build           CPU: data/hard_absent.jsonl from the eye-check verdicts

The 'full' caption is every claim sentence of the photo (Seen + Inferable + Non-visual), unfiltered.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config, data  # noqa: E402

WORK = config.DATA_DIR / "hard_absent_work"
EYE = Path(__file__).resolve().parents[1] / "eyecheck"   # verdict files, kept in git


# Concrete, photographable objects picked by hand from the 352 Seen head nouns (no people, roles,
# activities, places or abstract words), so that "Is there a X?" has a clear visual answer.
OBJECT_HEADS = set("""
apples bale barge barn barns beach bed bedding boat boats bombs booth booths boots bowl box brick
bridge bus buses butter cabin caliper cane canopies car cargo carriage cars cart chains chairs
chickens chimney coffin columns conveyor conveyors corn cow cows crane cranes crib cupboards dam
desk dogs eggs engine engines fan fire fish fixtures footbridge ford fruit furnaces garden gear
gears generators girder gun hammer hay heater highway howitzer hut ladders laundry letter logs
machine map milk mountains mule net nets orchard pails panel panels pile piles plane planes plate
porch poster posters posts potatoes pump river rope ropes sack shack shed shelves ship ships
sideboard sleds spillway stair stairway stove table tank tanker tanks tents tower tractor trailer
trailers train trawler tray trunk tubs turbines typewriter wagon wagons whales winch windlass wood
torch presses reflectors scrap sticks
""".split())


def full_caption(rec):
    return " ".join(s["text"].strip() for s in rec["segments"])


def vocab(records):
    """head noun -> the most common Seen sam3_prompt with that head (used as X for 'pushed')."""
    by_head = defaultdict(Counter)
    for r in records:
        for s in r["segments"]:
            if s["tier"] == "A" and s.get("sam3_prompt"):
                by_head[data.head_noun(s["sam3_prompt"])][s["sam3_prompt"].strip().rstrip(".")] += 1
    return {h: min(c.most_common(3), key=lambda kv: (-kv[1], len(kv[0])))[0] for h, c in by_head.items()}


def candidates():
    recs = data.load_claims()
    V = vocab(recs)
    heads = sorted(h for h in V if h in OBJECT_HEADS)
    named, pool, seen_keys = [], [], set()
    for r in recs:
        seen_txt = " ".join(s["text"] for s in r["segments"] if s["tier"] == "A")
        seen_heads = {data.head_noun(s["sam3_prompt"]) for s in r["segments"] if s["tier"] == "A" and s.get("sam3_prompt")}
        all_txt = full_caption(r) + " " + r["caption"]
        for h in heads:
            forms = data.noun_forms(h)
            if forms & seen_heads or data.mentions(seen_txt, forms):
                continue
            hits = [s for s in r["segments"] if s["tier"] in "BC" and data.mentions(s["text"], forms)]
            key = (r["lccn"], data._singular(h))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if hits:
                t = " ".join(s["text"] for s in hits).lower()
                word = next(f for f in sorted(forms, key=len, reverse=True) if re.search(rf"\b{re.escape(f)}\b", t))
                named.append(dict(lccn=r["lccn"], x=word, head=h, source="named",
                                  naming=" ".join(s["text"] for s in hits), tiers="".join(s["tier"] for s in hits)))
            elif not data.mentions(all_txt, forms):
                pool.append(dict(lccn=r["lccn"], x=h, head=h))
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "named_candidates.jsonl", "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in named)
    with open(WORK / "pool.jsonl", "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in pool)
    print(f"vocabulary {len(heads)} heads; named candidates {len(named)} in "
          f"{len({c['lccn'] for c in named})} photos; text-only pool {len(pool)} (photo, X) pairs")


def rank(batch=32):
    from vlm_context.model import YesNoScorer
    recs = {r["lccn"]: r for r in data.load_claims()}
    pool = [json.loads(l) for l in open(WORK / "pool.jsonl")]
    out = WORK / f"rank_{config.MODEL_SLUG}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in open(out) if l.strip()}
    jobs = []
    for x in sorted({p["x"] for p in pool}):
        jobs.append(dict(key=f"none|{x}", lccn=None, x=x, cond="none",
                         prompt=data.prompt_text("", data.question(x))))
    for p in pool:
        jobs.append(dict(key=f"{p['lccn']}|{p['x']}", lccn=p["lccn"], x=p["x"], cond="full",
                         prompt=data.prompt_text(full_caption(recs[p["lccn"]]), data.question(p["x"]))))
    jobs = [j for j in jobs if j["key"] not in done]
    print(f"[{config.MODEL_SLUG}] rank: {len(jobs)} text-only passes to do", flush=True)
    if not jobs:
        return
    s = YesNoScorer()
    with open(out, "a") as f:
        for b in range(0, len(jobs), batch):
            bj = jobs[b : b + batch]
            for j, r in zip(bj, s.score([j["prompt"] for j in bj], None)):
                f.write(json.dumps({k: v for k, v in j.items() if k != "prompt"} | {"logodds": r["logodds"]}) + "\n")
            f.flush()
            if (b // batch) % 200 == 0:
                print(f"  {b + len(bj)}/{len(jobs)}", flush=True)


def pushed_ranking(models):
    """Per photo, pool objects sorted by the mean (over models) caption shift, largest first."""
    shift = defaultdict(list)
    for m in models:
        rows = [json.loads(l) for l in open(WORK / f"rank_{m}.jsonl")]
        base = {r["x"]: r["logodds"] for r in rows if r["cond"] == "none"}
        for r in rows:
            if r["cond"] == "full":
                shift[(r["lccn"], r["x"])].append(r["logodds"] - base[r["x"]])
    per = defaultdict(list)
    for (l, x), v in shift.items():
        if len(v) == len(models):
            per[l].append((sum(v) / len(v), x, v))
    return {l: sorted(v, reverse=True) for l, v in per.items()}


def sheets(models, per_photo=1, max_pushed=120):
    """Tiles to check: every named candidate, and the top `per_photo` pushed objects of each photo,
    keeping the `max_pushed` with the largest caption push (all of them could not be checked by eye)."""
    import subprocess
    named = [json.loads(l) for l in open(WORK / "named_candidates.jsonl")]
    tiles = [dict(id=f"named|{c['lccn']}|{c['x']}", lccn=c["lccn"], label=f"named: {c['x']}  ({c['naming'][:60]})")
             for c in named]
    rk = pushed_ranking(models) if all((WORK / f"rank_{m}.jsonl").exists() for m in models) else {}
    pushed = sorted(((sh, l, x) for l in rk for sh, x, _ in rk[l][:per_photo]), reverse=True)[:max_pushed]
    for sh, l, x in pushed:
        tiles.append(dict(id=f"pushed|{l}|{x}", lccn=l, label=f"pushed: {x}  (shift {sh:+.1f})"))
    for kind in ("named", "pushed"):
        p = WORK / f"tiles_{kind}.jsonl"
        with open(p, "w") as f:
            f.writelines(json.dumps(t) + "\n" for t in tiles if t["id"].startswith(kind))
        subprocess.run([sys.executable, str(Path(__file__).parent / "contact_sheet.py"), str(p),
                        str(WORK / f"sheets_{kind}")], check=True)


def build(models):
    """Keep candidates judged 'absent' in eyecheck/hard_absent_verdicts.tsv (id<TAB>verdict<TAB>note)."""
    recs = {r["lccn"]: r for r in data.load_claims()}
    verdict = {}
    for line in open(EYE / "hard_absent_verdicts.tsv"):
        if line.strip() and not line.startswith("id\t"):
            p = line.rstrip("\n").split("\t")
            verdict[p[0]] = p[1]
    named = {f"named|{c['lccn']}|{c['x']}": c for c in map(json.loads, open(WORK / "named_candidates.jsonl"))}
    rk = pushed_ranking(models)
    items = []
    for vid, v in verdict.items():
        if v != "absent":
            continue
        src, lccn, x = vid.split("|", 2)
        rec = recs[lccn]
        caps = {"none": "", "full": full_caption(rec)}
        extra = {}
        if src == "named":
            caps["naming"] = named[vid]["naming"]
        else:
            extra["text_shift"] = next(s for s, xx, _ in rk[lccn] if xx == x)
        items.append(dict(id=f"{lccn}_{src}_{re.sub(r'[^a-z0-9]+', '-', x.lower())}", kind="absent", source=src,
                          lccn=lccn, x=x, head=data.head_noun(x), boxes=[], captions=caps, **extra))
    with open(config.DATA_DIR / "hard_absent.jsonl", "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    print(Counter(it["source"] for it in items), "->", config.DATA_DIR / "hard_absent.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["candidates", "rank", "sheets", "build"])
    ap.add_argument("--models", default="qwen3-vl-4b-instruct,gemma-4-12b-it")
    a = ap.parse_args()
    ms = a.models.split(",")
    {"candidates": candidates, "rank": rank, "sheets": lambda: sheets(ms), "build": lambda: build(ms)}[a.step]()
