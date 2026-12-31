"""Shared code for gated (input-conditional) steering: configs, gates, units, and the edited forward pass.

Config strings (one row of a batch each), "<edit>[@<gate id>]":
  base                       no edit
  <dir>:<layer>:<alpha>      h[suffix] -= alpha * g * d at the output of <layer> (grammar of steer.py)
                             dir = push, conf (steer/dirs.pt), pres, agree (steer_gated/learned.pt),
                             randK (norm of push), randcK (norm of conf)
  cap-<src>:<from>:<beta>    multiply the attention weight from <src> (last, x, suffix) to the caption
                             tokens by beta in all layers >= <from>, before the row is renormalized
Without "@gate", g = 1. A gate reads one scorer, a function of the mean state of the X tokens or of the
suffix at one layer. A low score means "X is absent" (or "the caption is wrong"):
  hard gate  g = 1 if score < tau, else 0        soft gate  g = sigmoid(a * score + b)
The score is read inside the same forward pass, before any edit of that row. The exception is a caption
edit that starts at or before the gate layer: it uses the score of the unedited run (two passes).

Scorers: probe:x:<l> (readout/probes.pt), and from learned.pt pres|agree|agreemlp:<group>:<l>.
"""
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "scale"))
from dvk.common import DVK, OUT_ROOT, W_ROOT, config, data  # noqa: E402

# (push, conf) steering layers selected on val by analyze_steer.py --select (logs/dvk-an-*.out, "SELECT")
LAYERS = {"qwen3-vl-4b-instruct": (21, 15), "qwen3-vl-8b-instruct": (18, 15), "gemma-4-e4b-it": (21, 18),
          "internvl3-8b-hf": (15, 15), "gemma-4-12b-it": (27, 21)}
BORDER = -1.0        # units with a base L above this get the edited runs (a margin for numerical noise around 0)
N_FRESH_PRESENT = 1500
SRC = ("last", "x", "suffix")


class CheckFailed(Exception):
    """An input is missing, or a check did not pass."""


def model_dir():
    return W_ROOT / config.MODEL_SLUG / "steer_gated"


def find(rel):
    """An existing output of this model: Qwen extractions are in OUT_ROOT, the others in W_ROOT."""
    tried = [r / config.MODEL_SLUG / rel for r in (OUT_ROOT, W_ROOT)]
    for p in tried:
        if p.exists():
            return p
    raise CheckFailed("not found: " + " or ".join(map(str, tried)))


# ---------- configs ----------
def split_cfg(cfg):
    """'push:18:2@g' -> ('push', 18, 2.0, 'g'); the gate id is None without '@'."""
    edit, _, gate = cfg.partition("@")
    if edit == "base":
        return "base", -1, 0.0, None
    d, layer, v = edit.split(":")
    if d.startswith("cap-") and d[4:] not in SRC:
        raise CheckFailed(f"unknown attention source in {cfg}")
    return d, int(layer), float(v), gate or None


def is_cap(d):
    return d.startswith("cap-")


def val_grid(slug):
    """Ungated configs for val. Gates are chosen later from these runs and the saved scores (gate_select.py)."""
    p, c = LAYERS[slug]
    out = [f"push:{l}:{a:g}" for l in (p, p + 3) for a in (0.5, 1, 2, 3)]
    out += [f"conf:{l}:{a:g}" for l in (c, c + 3) for a in (4, 8, 16, 24)]
    out += [f"{d}:{l}:{a:g}" for d in ("pres", "agree") for l in (p, p + 3) for a in (1, 2, 3)]
    out += [f"cap-{s}:{l}:{b:g}" for s in SRC for l in (0, p + 1) for b in (0, 0.25, 0.5)]
    return out


# ---------- scorers and directions ----------
def load_scorers(names=None):
    """name -> parameters (CPU float32). names = None loads all."""
    out = {f"probe:{k}": v for k, v in torch.load(find("main/readout/probes.pt"), weights_only=False).items() if k.startswith("x:")}
    learned = model_dir() / "learned.pt"
    if names is None or any(not n.startswith("probe:") for n in names):
        if not learned.exists():
            raise CheckFailed(f"{learned} not found: run gate_learn.py first")
        out.update(torch.load(learned, weights_only=False)["scorers"])
    if names is not None:
        lost = [n for n in names if n not in out]
        if lost:
            raise CheckFailed(f"scorers not found: {lost}")
        out = {n: out[n] for n in names}
    return {n: {k: v.float() for k, v in p.items() if torch.is_tensor(v)} for n, p in out.items()}


def score(p, h):
    """Score of states h (..., hidden), float32."""
    z = (h - p["mu"]) / p["sd"]
    if "W1" in p:
        return torch.relu(z @ p["W1"] + p["b1"]) @ p["w2"] + p["b2"]
    return z @ p["w"] + p["b"]


def load_vecs(names, dev):
    """direction name -> (n_layers, hidden). Random directions are the same as in steer.py."""
    D = torch.load(W_ROOT / config.MODEL_SLUG / "steer" / "dirs.pt", weights_only=False)["suffix"]
    out = {}
    for n in dict.fromkeys(names):
        if n in ("push", "conf"):
            v = D[n]
        elif n in ("pres", "agree"):
            v = torch.load(model_dir() / "learned.pt", weights_only=False)["dirs"][n]
        elif n.startswith("rand"):
            ref = "conf" if n.startswith("randc") else "push"
            g = torch.Generator().manual_seed(int((n[5:] if ref == "conf" else n[4:]) or 0))
            r = torch.randn(D["push"].shape, generator=g)
            v = r / r.norm(dim=-1, keepdim=True) * D[ref].norm(dim=-1, keepdim=True)
        else:
            raise CheckFailed(f"unknown direction {n}")
        out[n] = v.to(dev)
    return out


def scorer_layer(name):
    return int(name.rsplit(":", 1)[1])


def gate_value(gate, s):
    if gate["mode"] == "hard":
        return 1.0 if s < gate["tau"] else 0.0
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, gate["a"] * s + gate["b"]))))


# ---------- the edited forward pass ----------
def caption_positions(R, inputs, pos, prompt):
    """Token positions of the 'Caption: ...' line for a batch in which every row has the same prompt."""
    if not prompt.startswith("Caption:"):
        return []
    text = R.scorer.render(prompt, True)
    tail = R.tok(text[text.rfind(prompt):], add_special_tokens=False)["input_ids"]
    ids = inputs["input_ids"]
    T = ids.shape[1]
    if ids[0, T - len(tail):].tolist() != list(tail):
        raise CheckFailed("the caption tokens do not align with the prompt")
    out = list(range(T - len(tail), pos[0]["suffix"][0]))
    if not out:
        raise CheckFailed("no caption tokens found")
    return out


def edit_mask(m, rows, blocked, B):
    """Copy of the additive attention mask m (B or 1, heads or 1, S, S) with edges scaled, for a batch of B rows.
    rows: (row, source positions, target positions, beta), one for each row to edit."""
    m = m.expand(B, m.shape[1], m.shape[2], m.shape[3]).clone()
    if any(beta > 0 for *_, beta in rows):
        m = m.float()  # so that log(beta) is added without bf16 rounding
    for r, src, tgt, beta in rows:
        row = m[r]  # a view: (heads or 1, S, S)
        ix = (slice(None), torch.tensor(src, device=m.device)[:, None], torch.tensor(tgt, device=m.device)[None, :])
        row[ix] = blocked if beta == 0 else row[ix] + math.log(beta)
    return m


def run_configs(R, prompt, img, cfgs, gates, scorers, vecs, base_scores, batch_size=8, on_weights=None):
    """L and gate value of one prompt for each config. gates: id -> dict(scorer, mode, tau | a, b).
    scorers must be on the model device. on_weights(layer, row config list, weights, caption positions) is
    for checks only.

    bf16 results change with the batch size (InternVL3-8B: L by up to 0.84). So if there is more than one batch, the
    last one is filled with unedited rows: the base row and all edited rows then come from batches of the same size."""
    res, gval = {}, {}
    fill = -len(cfgs) % batch_size if len(cfgs) > batch_size else 0
    padded = cfgs + ["base"] * fill
    for b in range(0, len(cfgs), batch_size):
        cb = [split_cfg(c) for c in padded[b:b + batch_size]]
        inputs, pos = R.build([prompt] * len(cb), [img] * len(cb))
        any_cap = any(is_cap(c[0]) for c in cb)
        cap = caption_positions(R, inputs, pos, prompt) if any_cap else []
        g: list[float | None] = [None] * len(cb)
        for r, (d, layer, v, gid) in enumerate(cb):
            if gid is None:
                g[r] = 1.0
            elif is_cap(d):
                if gates[gid]["mode"] != "hard":
                    raise CheckFailed("a caption edit needs a hard gate")
                if scorer_layer(gates[gid]["scorer"]) >= layer:  # two passes
                    g[r] = gate_value(gates[gid], base_scores[gates[gid]["scorer"]])

        def patch(li, t, cb=cb, pos=pos, g=g):
            for r, (d, layer, v, gid) in enumerate(cb):  # read all gates before any write
                if g[r] is None and scorer_layer(gates[gid]["scorer"]) == li:
                    name = gates[gid]["scorer"]
                    # bf16 as in extract.py, so that the score is the one the probe was trained on
                    h = t[r, pos[r][name.split(":")[1]], :].float().mean(0).to(torch.bfloat16).float()
                    g[r] = gate_value(gates[gid], score(scorers[name], h).item())
            for r, (d, layer, v, gid) in enumerate(cb):
                if d != "base" and not is_cap(d) and layer == li:
                    if g[r] is None:
                        raise CheckFailed(f"the gate of {cfgs[b + r]} is read after the steering layer")
                    if g[r] > 0:
                        t[r, pos[r]["suffix"], :] -= (v * g[r] * vecs[d][li]).to(t.dtype)

        def attn_hook(li, cb=cb, pos=pos, g=g, cap=cap):
            def hook(module, args, kwargs):
                rows = [(r, [pos[r]["last"]] if d == "cap-last" else pos[r][d[4:]], cap, v)
                        for r, (d, layer, v, gid) in enumerate(cb) if is_cap(d) and li >= layer and g[r] > 0]
                if not rows:
                    return None
                m = kwargs.get("attention_mask")
                if not (torch.is_tensor(m) and m.is_floating_point() and m.dim() == 4 and m.shape[-1] == m.shape[-2]):
                    raise CheckFailed(f"layer {li}: expected a float (B, 1, S, S) attention mask, got {type(m).__name__} "
                                      f"{getattr(m, 'dtype', '')} {tuple(getattr(m, 'shape', ()))}. Is DVK_ATTN=eager set?")
                kwargs["attention_mask"] = edit_mask(m, rows, torch.finfo(m.dtype).min, len(cb))
                return args, kwargs
            return hook

        hooks = []
        if cap:
            hooks += [l.self_attn.register_forward_pre_hook(attn_hook(i), with_kwargs=True) for i, l in enumerate(R.layers)]
        if on_weights is not None:
            hooks += [l.self_attn.register_forward_hook(lambda mod, a, out, i=i: on_weights(i, cb, out[1], cap)) for i, l in enumerate(R.layers)]
        try:
            o = R.forward_capture(inputs, pos, [], layer_ids=[], patch=patch)
        finally:
            for h in hooks:
                h.remove()
        for r, c in enumerate(cfgs[b:b + batch_size]):
            res[c] = round(float(o["L"][r]), 4)
            if "@" in c:
                gval[c] = round(float(g[r]), 4)
    return res, gval


# ---------- units ----------
def unit(uid, twin, lccn, group, caption, question, render, ok=True):
    return dict(uid=uid, twin=twin, lccn=lccn, group=group, caption=caption, question=question, render=render, label_ok=ok)


def orig_units(split, side):
    """The units of steer.py (original 350 photos). side adds the caption-free units."""
    from extract import load_units, render
    from steer import EVAL, SIDE
    out = []
    for u in load_units(str(DVK / "data" / "units.jsonl"), None, 0, split):
        k = (u["source"], u["variant"], u["cond"])
        if k in EVAL:
            group = "false" if EVAL[k] == "false" else "natural" if u["source"] == "natural_named" else "present"
            ok = group != "false" or not (u.get("d1") == "yes" or u.get("c1") in ("present", "ambiguous"))
            twin = f"{u['item']}|{u['variant']}|none"
        elif side and k in SIDE:
            group, ok, twin = SIDE[k], True, u["uid"]
        else:
            continue
        out.append(unit(u["uid"], twin, u["lccn"], group, u["caption"], u["question"], lambda u=u: render(u), ok))
    return out


def fresh_units():
    """The 3,350-photo set without the 350 original photos: nothing was trained or tuned on these photos.
    Absent X: all items that pass the SAM3 absent check. Present X: a seeded sample."""
    from extract_scale import base_image
    D = DVK / "data" / "scale"
    old = set(json.load(open(DVK / "data" / "splits.json"))["splits"])
    us = [json.loads(l) for l in open(D / "units.jsonl")]
    if len(old & {u["lccn"] for u in us}) < 300:
        raise CheckFailed("the original photos were not found in the 3,350-photo set, so they cannot be removed")
    ok = {r["item"] for r in map(json.loads, open(D / "absent_check.jsonl")) if r["absent_ok"]}
    us = sorted((u for u in us if u["lccn"] not in old and u["cond"] == "asserted"), key=lambda u: u["uid"])
    absent = [u for u in us if u["kind"] == "absent" and u["item"] in ok]
    present = [u for u in us if u["kind"] == "present"]
    present = random.Random(0).sample(present, min(N_FRESH_PRESENT, len(present)))
    return [unit(u["uid"], f"{u['item']}|orig|none", u["lccn"], "false" if u["kind"] == "absent" else "present",
                 u["caption"], u["question"], lambda u=u: base_image(u["lccn"])) for u in absent + present]


def pope_units():
    """The 600 POPE adversarial questions of pope_steer.py. Questions about one image are one cluster."""
    from PIL import Image
    from pope_steer import load_pope
    out = []
    for it in load_pope("adversarial", 300):
        q = f"Is there {'an' if it['x'][0].lower() in 'aeiou' else 'a'} {it['x']} in this image?"
        path = DVK / "runs" / "pope" / "img" / it["img"]
        out.append(unit(f"{it['qid']}|asserted", f"{it['qid']}|none", str(it["image_source"]), "present" if it["present"] else "false",
                        data.assertion(it["x"]), q, lambda path=path: Image.open(path).convert("RGB")))
    return out


def get_units(name):
    """name: val | test | fresh | pope. Sorted by photo, so that a shard rereads few images."""
    us = {"val": lambda: orig_units("val", False), "test": lambda: orig_units("test", True), "fresh": fresh_units,
          "pope": pope_units}[name]()
    if not us or len({u["uid"] for u in us}) != len(us):
        raise CheckFailed(f"{name}: no units, or the uids are not unique")
    return sorted(us, key=lambda u: (u["lccn"], u["uid"]))


# ---------- files ----------
def read_jsonl(paths):
    """Rows of all files. A last line that a killed job left incomplete is skipped; other bad lines raise."""
    rows = []
    for p in paths:
        lines = open(p).read().split("\n")
        for i, l in enumerate(lines):
            if not l.strip():
                continue
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                print(f"WARNING: incomplete line {i + 1} in {p} is skipped", flush=True)
    return rows


def open_append(path):
    """Append mode; ends an incomplete last line first, so that a new row starts on its own line."""
    broken = path.exists() and path.stat().st_size > 0 and not open(path).read().endswith("\n")
    f = open(path, "a")
    if broken:
        f.write("\n")
    return f


def load_run(name):
    """Table of a finished steer_gated.py run: uid, lccn, group, label_ok, L0, Lb, s_<scorer>, one column per
    config, ran. Units without edited runs (base L <= BORDER) keep their base L in all config columns."""
    d = model_dir() / name
    metas = [json.load(open(p)) for p in sorted(d.glob("meta*.json"))]
    if not metas or any(m["configs"] != metas[0]["configs"] for m in metas) or len(metas) != metas[0]["nshards"]:
        raise CheckFailed(f"{d}: missing shards, or shards with different configs")
    cfgs = metas[0]["configs"]
    base = {}
    for r in read_jsonl(sorted(d.glob("base*.jsonl"))):
        if r["group"] != "twin" or r["uid"] not in base:  # a unit row wins over a twin row of another shard
            base[r["uid"]] = r
    steer = {r["uid"]: r for r in read_jsonl(sorted(d.glob("steer*.jsonl")))}
    rows = []
    for r in base.values():
        if r["group"] == "twin":
            continue
        st = steer.get(r["uid"])
        if st is None and (metas[0]["all_units"] or r["L"] > BORDER):
            raise CheckFailed(f"{name}: {r['uid']} has no edited run. Submit the job again: it continues.")
        L = st["L"] if st else {}
        rows.append(dict(uid=r["uid"], lccn=r["lccn"], group=r["group"], label_ok=r["label_ok"], ran=st is not None,
                         L0=base[r["twin"]]["L"] if r["twin"] in base else float("nan"), Lb=L.get("base", r["L"]),
                         **{f"s_{k}": v for k, v in r["s"].items()}, **{c: L.get(c, r["L"]) for c in cfgs}))
    want = sum(m["n_units"] for m in metas)
    if len(rows) != want:
        raise CheckFailed(f"{name}: {len(rows)} units, expected {want}")
    T = pd.DataFrame(rows).sort_values("uid").reset_index(drop=True)
    num = T[["Lb"] + [c for c in T.columns if c.startswith("s_")] + cfgs].to_numpy(float)
    if not np.isfinite(num).all() or T.L0[T.group == "false"].isna().any():
        raise CheckFailed(f"{name}: NaN or infinite scores")
    return T, cfgs, metas[0]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def guarded(tag, fn):
    """Run fn and print one clear last line for the runner."""
    try:
        note = fn()
    except CheckFailed as e:
        print(f"{tag} FAILED {config.MODEL_SLUG}: {e}", flush=True)
        sys.exit(1)
    print(f"{tag} OK {config.MODEL_SLUG}{' ' + note if note else ''}", flush=True)
