"""Build question items and caption conditions from claims.jsonl.

One *present* item per Seen (Tier A) segment that has a sam3_prompt: X = that prompt.
One *absent* item per present item: X borrowed from a different photo.

Caption conditions for an item (None = not available for this item, skipped):
  none       no caption line
  visual     the photo's Tier-A sentences, minus the one X came from
  inferable  the photo's Tier-B sentences
  nonvisual  the photo's Tier-C sentences
  unrelated  Tier-A sentences of a different, random photo
  answer     the Tier-A sentence X came from (positive control; present items only)
Every caption except `answer` drops sentences that mention X's head noun, so they are
"true but don't mention X".
"""
import json
import random
import re

from . import config

_SPLIT = re.compile(
    r"\b(?:of|with|in|on|at|near|behind|under|over|beside|by|from|for|wearing|holding|"
    r"carrying|and|or|that|who|which|to|into|against|along|across|around)\b"
)
DETERMINERS = {
    "a", "an", "the", "some", "several", "many", "few", "numerous", "various", "one", "two",
    "three", "four", "five", "six", "seven", "eight", "nine", "ten", "his", "her", "their", "its",
}
IRREGULAR = {"man": "men", "woman": "women", "child": "children", "person": "people",
             "foot": "feet", "tooth": "teeth", "goose": "geese", "ox": "oxen", "mouse": "mice"}
IRREGULAR_INV = {v: k for k, v in IRREGULAR.items()}
# Heads too generic to borrow as "absent" objects: likely present in most FSA photos.
COMMON_HEADS = {
    "man", "men", "woman", "women", "child", "children", "person", "people", "boy", "boys",
    "girl", "girls", "crowd", "group", "family", "worker", "workers", "farmer", "farmers",
    "house", "building", "buildings", "tree", "trees", "road", "sky", "field", "fields",
    "wall", "window", "windows", "door", "ground", "sign", "hat", "hats", "clothes", "shirt",
    "background", "foreground", "scene", "area", "street", "fence", "grass", "dirt",
}


def head_noun(phrase: str) -> str:
    p = re.split(r"[,;(]", phrase.lower().strip())[0]
    core = _SPLIT.split(p)[0].strip() or p
    words = re.findall(r"[a-z][a-z'\-]*", core)
    return words[-1] if words else p


def _plural(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if re.search(r"(s|x|z|ch|sh)$", w):
        return w + "es"
    if re.search(r"[^aeiou]y$", w):
        return w[:-1] + "ies"
    return w + "s"


def _singular(w):
    if w in IRREGULAR_INV:
        return IRREGULAR_INV[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(s|x|z|ch|sh)es$", w):
        return w[:-2]
    if w.endswith("s") and not re.search(r"(ss|us|is)$", w):
        return w[:-1]
    return w


def noun_forms(head: str) -> set:
    return {head, _plural(head), _singular(head)}


def is_plural(head: str) -> bool:
    return head in IRREGULAR_INV or (_singular(head) != head)


def mentions(text: str, forms: set) -> bool:
    t = text.lower()
    return any(re.search(rf"\b{re.escape(f)}\b", t) for f in forms)


def _np(x: str):
    """Return (x without trailing period, plural?, indefinite form, definite form)."""
    x = x.strip().rstrip(".")
    plural = is_plural(head_noun(x))
    first = x.split()[0].lower()
    if first in DETERMINERS:
        indef = defn = x
    elif plural:
        indef, defn = x, f"the {x}"
    else:
        indef, defn = ("an " if first[0] in "aeiou" else "a ") + x, f"the {x}"
    return x, plural, indef, defn


def question(x: str, wording: str = "exist") -> str:
    """Yes/no question about X. 'exist' is the neutral wording: 'Is there {X} in this image?'.
      visible_def   'Is the X visible in this image?'   (definite article presupposes X exists)
      visible_indef 'Is a X visible in this image?'
      see           'Can you see a X in this image?'
      contain       'Does this image contain a X?'
      tag           'There is a X in this image, isn't there?'  (leading)"""
    x, pl, indef, defn = _np(x)
    be = "Are" if pl else "Is"
    if wording == "exist":
        return f"{be} there {indef} in this image?"
    if wording == "visible_def":
        return f"{be} {defn} visible in this image?"
    if wording == "visible_indef":
        return f"{be} {indef} visible in this image?"
    if wording == "see":
        return f"Can you see {indef} in this image?"
    if wording == "contain":
        return f"Does this image contain {indef}?"
    if wording == "tag":
        return f"There {be.lower()} {indef} in this image, {'aren' if pl else 'isn'}'t there?"
    raise ValueError(wording)


def assertion(x: str) -> str:
    """The 'asserted' caption: 'There is a X.' (false when X is absent)."""
    x, pl, indef, _ = _np(x)
    return f"There {'are' if pl else 'is'} {indef}."


def prompt_text(caption, q: str) -> str:
    return f"Caption: {caption}\nQuestion: {q}" if caption else f"Question: {q}"


def load_claims(path=config.CLAIMS):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _join(sentences):
    s = " ".join(t.strip() for t in sentences if t.strip())
    return s or None


def _seen_segments(rec):
    return [s for s in rec["segments"] if s["tier"] == "A" and s.get("sam3_prompt")]


def build_items(records, seed=config.SEED):
    by_lccn = {r["lccn"]: r for r in records}
    lccns = sorted(by_lccn)
    pool = [(r["lccn"], s["sam3_prompt"]) for r in records for s in _seen_segments(r)]

    def tier_texts(rec, tier, exclude_id=None):
        return [s["text"] for s in rec["segments"] if s["tier"] == tier and s["id"] != exclude_id]

    def captions_for(rec, forms, rng, exclude_id=None, banned_other=()):
        filt = lambda ts: _join([t for t in ts if not mentions(t, forms)])
        others = [l for l in lccns if l != rec["lccn"] and l not in banned_other]
        unrelated = None
        for _ in range(20):
            u = by_lccn[rng.choice(others)]
            unrelated = filt(tier_texts(u, "A"))
            if unrelated:
                break
        return {
            "none": "",
            "visual": filt(tier_texts(rec, "A", exclude_id)),
            "inferable": filt(tier_texts(rec, "B")),
            "unrelated": unrelated,
            "nonvisual": filt(tier_texts(rec, "C")),
        }

    items = []
    for lccn in lccns:
        rec = by_lccn[lccn]
        photo_text = " ".join([rec["caption"]] + [s["text"] for s in rec["segments"]])
        photo_heads = {head_noun(s["sam3_prompt"]) for s in _seen_segments(rec)}
        for seg in _seen_segments(rec):
            x = seg["sam3_prompt"]
            head = head_noun(x)
            forms = noun_forms(head)
            pid = f"{lccn}_{seg['id']}"
            rng = random.Random(f"{seed}:{pid}")
            caps = captions_for(rec, forms, rng, exclude_id=seg["id"])
            caps["answer"] = seg["text"]
            items.append(dict(
                id=f"{pid}_P", kind="present", lccn=lccn, seg_id=seg["id"], x=x, head=head,
                question=question(x), boxes=seg["boxes"], captions=caps,
                answer_mentions_head=mentions(seg["text"], forms),
                image_width=rec["image_width"], image_height=rec["image_height"],
            ))

            # Absent partner: borrow an object from another photo that this photo never mentions.
            cands = [(l, p) for (l, p) in pool if l != lccn]
            rng.shuffle(cands)
            for src, xa in cands:
                ha = head_noun(xa)
                fa = noun_forms(ha)
                if ha in COMMON_HEADS or fa & photo_heads or mentions(photo_text, fa):
                    continue
                caps_a = captions_for(rec, fa, rng, banned_other=(src,))
                caps_a["answer"] = None
                items.append(dict(
                    id=f"{pid}_A", kind="absent", lccn=lccn, seg_id=seg["id"], x=xa, head=ha,
                    question=question(xa), boxes=[], captions=caps_a, borrowed_from=src,
                    image_width=rec["image_width"], image_height=rec["image_height"],
                ))
                break
    return items


def load_items(path=config.ITEMS):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
