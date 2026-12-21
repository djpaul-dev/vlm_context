"""The two V1 data sets behind one interface: which items, which captions, which photo. No torch.

    ds = v1_data.load("coco")          # or "fsa"
    for it, partner in ds.units: ...   # a present item and the absent item on the same image
    ds.conds(it)                       # the captions the item has, in display order
    ds.open_image(it)

Both data sets use DJ's item schema. FSA items are his; COCO items are internals/data/coco_items.jsonl,
built by internals/scripts/v1_coco_items.py. COCO files are read from ~/vlm_context_data/coco.
"""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import base as B
from vlm_context import config, data

COCO_DIR = Path.home() / "vlm_context_data" / "coco"
DATA = B.REPO / "internals" / "data"
COCO_ITEMS, S400 = DATA / "coco_items.jsonl", DATA / "coco_s400.json"
V1 = B.RESULTS / "v1"
PARTS = V1 / "parts"
CONDS = {
    ("coco", "present"): ["none", "human_names", "human_silent", "other_image", "asserted", "negated", "mention"],
    ("coco", "absent"): ["none", "human_any", "other_names", "asserted", "negated", "mention"],
    ("fsa", "present"): config.CONDITIONS + ["negated", "mention"],
    ("fsa", "absent"): ["none", "asserted", "negated", "mention"],
}


def slug(model_id=None):
    """'qwen3-vl-4b' from 'Qwen/Qwen3-VL-4B-Instruct'."""
    return (model_id or config.MODEL_ID).split("/")[-1].lower().removesuffix("-instruct")


def negation(x):
    """'There is no X.' ('There are no X.' for plurals). A leading determiner goes: 'two ships' gives
    'There are no ships.'"""
    x, plural, _, _ = data._np(x)
    words = x.split()
    if words[0].lower() in data.DETERMINERS and len(words) > 1:
        x = " ".join(words[1:])
    return f"There {'are' if plural else 'is'} no {x}."


def mention(x):
    """'The question is about a X.', with the indefinite form of data._np."""
    return f"The question is about {data._np(x)[2]}."


def one_copy(df, keys, scores, tol=1e-3):
    """Part files may hold a row twice, from two jobs. Both must give the same scores; one is kept."""
    twice = df[df.duplicated(keys, keep=False)]
    if len(twice):
        g = twice.groupby(keys)[scores]
        gap = float((g.max() - g.min()).max().max())
        print(f"{len(twice)} rows are in two part files; largest difference between the copies: {gap:.2e}")
        assert gap <= tol, "CHECK FAILED: the same pass gave two scores in two jobs"
    return df.drop_duplicates(keys)


def item_key(it):
    """A short hash of what the model is asked about an item. Every result row carries it, so that rows made from
    another version of the item list are noticed and not mixed in."""
    return hashlib.sha1(json.dumps([it["lccn"], B.item_question(it), it["boxes"], it["captions"]], sort_keys=True).encode()).hexdigest()[:12]


class Dataset:
    def __init__(self, name, units):
        self.name, self.units, self.files = name, units, {}
        self.items = {it["id"]: it for u in units for it in u}
        assert len(self.items) == 2 * len(units)
        for a, b in units:
            assert a["kind"] == "present" and b["kind"] == "absent" and a["lccn"] == b["lccn"] and b["id"] == B.partner_id(a["id"])

    def conds(self, it):
        return [c for c in CONDS[self.name, it["kind"]] if it["captions"].get(c) is not None]

    def check_keys(self, df, where):
        """Stop if a row of df was made from another version of its item."""
        key = {i: item_key(it) for i, it in self.items.items()}
        bad = [i for i, k in zip(df.item, df.item_key) if key.get(i) != k]
        assert not bad, f"{where}: {len(bad)} rows come from another item list, such as {bad[0]}. Delete those part files and run again."

    def path(self, it):
        return config.IMG_DIR / f"{it['lccn']}.jpg" if self.name == "fsa" else COCO_DIR / "val2017" / f"{int(it['lccn']):012d}.jpg"

    def read_ahead(self, units):
        """Start reading the photos of these units in the background: the filesystem can take a second per file,
        and the GPU would wait for it."""
        pool = ThreadPoolExecutor(4)
        for it, _ in units:
            if it["lccn"] not in self.files:
                self.files[it["lccn"]] = pool.submit(self.path(it).read_bytes)

    def open_image(self, it):
        f = self.files.get(it["lccn"])
        return Image.open(self.path(it) if f is None else io.BytesIO(f.result())).convert("RGB")


def load(name):
    if name == "fsa":
        items = B.load_items()
        by_id = {i["id"]: i for i in items}
        units = [(i, by_id[B.partner_id(i["id"])]) for i in B.matched_items(items)]
        for u in units:
            for it in u:
                it["captions"]["negated"], it["captions"]["mention"] = negation(it["x"]), mention(it["x"])
    else:
        with open(COCO_ITEMS) as f:
            items = [json.loads(line) for line in f if line.strip()]
        by_id = {i["id"]: i for i in items}
        units = [(i, by_id[B.partner_id(i["id"])]) for i in items if i["kind"] == "present"]
        assert len(items) == 2 * len(units)
        for it in items:
            assert it["question"] == data.question(it["x"]) and it["captions"]["asserted"] == data.assertion(it["x"])
            assert it["captions"]["negated"] == negation(it["x"]) and it["captions"]["mention"] == mention(it["x"])
    return Dataset(name, units)


def s400(ds):
    """The fixed subset of Stage 4, as units."""
    ids = json.loads(S400.read_text())["items"]
    by = {u[0]["id"]: u for u in ds.units}
    assert len(ids) == len(set(ids)) == 400
    return [by[i] for i in ids]
