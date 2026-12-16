"""Load extract.py outputs into tables and tensors."""
import json
from pathlib import Path

import pandas as pd
import torch

from .common import DVK, OUT_ROOT


def load_units(path=DVK / "data" / "units.jsonl"):
    return pd.DataFrame([json.loads(l) for l in open(path)])


def load_scores(model_slug, name="main"):
    d = OUT_ROOT / model_slug / name
    rows = []
    for p in sorted(d.glob("scores*.jsonl")):
        for l in open(p):
            if l.strip():
                rows.append(json.loads(l))
    df = pd.DataFrame(rows).drop_duplicates("uid", keep="last")
    u = load_units()
    return df.merge(u, on="uid", how="left")


def load_acts(model_slug, name="main", groups=("last", "x", "suffix", "img", "box"), uids=None, dtype=torch.float32, mmap=False):
    """Returns {group: {uid: tensor(n_layers, H)}} (dtype; bf16 halves memory) for the requested uids (all if None)."""
    d = OUT_ROOT / model_slug / name
    want = set(uids) if uids is not None else None
    out = {g: {} for g in groups}
    for p in sorted(d.glob("acts*.pt")):
        for rec in torch.load(p, weights_only=False, mmap=mmap):
            if want is not None and rec["uid"] not in want:
                continue
            for g in groups:
                if g in rec:
                    out[g][rec["uid"]] = rec[g].to(dtype).clone() if mmap else rec[g].to(dtype)
    return out


def meta(model_slug, name="main"):
    return json.load(open(OUT_ROOT / model_slug / name / "meta.json"))
