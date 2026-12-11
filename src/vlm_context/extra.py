"""Round 3 helpers: neutral filler captions, image-edit levels, matched items, extra item sets.

Filler: bland catalog boilerplate with no visual content, no objects, no people and no
instructions, cut to an exact token count with the scoring model's own tokenizer.
"""
import json

from . import config

FILLER = (
    "This record was entered into the catalog as part of a routine update. "
    "The entry follows the standard format used for the rest of the series. "
    "Some fields were left blank when the information was not available at the time. "
    "Numbers were assigned in the order in which the entries were processed. "
    "Later revisions corrected minor spelling and formatting issues. "
    "The catalog is checked on a fixed schedule, and changes are noted in a separate log. "
    "Older entries were converted from an earlier system without changes to their content. "
    "The series contains entries of several different lengths. "
    "Each entry is reviewed once before it is published. "
    "Dates in the catalog follow a single format throughout. "
    "Where two entries share a number, the later one has a letter added to it. "
    "The descriptions were written over many years and vary somewhat in style. "
    "Abbreviations are expanded wherever their meaning is clear. "
    "Cross references point to related entries in the same series. "
    "Notes of this kind appear at the end of many entries. "
    "The information here is provided as it was originally recorded. "
    "Corrections may be submitted through the usual channels. "
    "The present version replaces all earlier versions of this record. "
    "No part of this note refers to any other entry. "
    "Further updates are expected as the work continues."
)
FILLER_LENGTHS = [25, 50, 100, 200]
FILLER_CONDS = [f"filler{n}" for n in FILLER_LENGTHS] + ["fillernv"]


def n_tokens(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"]) if text else 0


def filler(tok, n):
    """The first n tokens of FILLER (repeated if needed), ending on a whole word."""
    text = FILLER
    while n_tokens(tok, text) < n + 2:
        text = text + " " + FILLER
    ids = tok(text, add_special_tokens=False)["input_ids"]
    out = tok.decode(ids[:n])
    nxt = tok.decode(ids[n : n + 1])
    if nxt and not nxt[0].isspace():  # cut fell inside a word: drop the partial word
        out = out.rsplit(" ", 1)[0]
    return out.strip()


def add_filler_captions(items, tok):
    """filler25..filler200 (same text for every item) and fillernv (cut to the token length of
    the item's own non-visual caption; None when the item has none)."""
    fixed = {f"filler{n}": filler(tok, n) for n in FILLER_LENGTHS}
    cache = {}
    for it in items:
        it["captions"].update(fixed)
        nv = it["captions"].get("nonvisual")
        if nv:
            k = n_tokens(tok, nv)
            if k not in cache:
                cache[k] = filler(tok, k)
            it["captions"]["fillernv"] = cache[k]
        else:
            it["captions"]["fillernv"] = None
    return fixed


# Object blur at six strengths: fraction of the full erase-blur radius (0 = untouched, 1 = erase).
OBJ_BLUR_FRACS = [0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1]
# Whole-image blur at six strengths: radius as a fraction of the long side; the last is blank grey.
GLOBAL_BLUR = [0, 0.004, 0.008, 0.016, 0.032, "grey"]
GREY = (128, 128, 128)

MATCH_CONDS = ["visual", "inferable", "unrelated", "nonvisual", "answer"]


def matched(items):
    """Present items with boxes and every caption condition: the 208 'matched' questions."""
    return [it for it in items if it["kind"] == "present" and it["boxes"]
            and all(it["captions"].get(c) is not None for c in MATCH_CONDS)]


INPAINT_DIR = config.SCRATCH / "inpaint"
HARD_ABSENT = config.DATA_DIR / "hard_absent.jsonl"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
