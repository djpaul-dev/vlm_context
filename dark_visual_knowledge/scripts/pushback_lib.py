"""Shared code for the push-back experiment (PUSHBACK.md): parts, cases, and one forward pass with edits.

Part     "mlp:29-35" or "attn:24": the attention or MLP blocks of these layers, taken together.
Case     one question about one photo version, with a kind:
           borrowed  X is absent (X comes from another photo)      group absent
           blurred   X is absent (its boxes are blurred)           group absent
           present   X is present                                  group present
Caption  none | asserted "There is a X." | mention "The question is about a X." | negated "There is no X."
         | neutral "This is a photo."

Site     a tensor in the model, read or edited only at the suffix positions (question + template tail, the same
         text for every caption, so runs align from the end):
           out_attn:l  out_mlp:l   what the block adds to the residual stream (Gemma: after the block's post-norm)
           out_ple:l               the per-layer-input branch (Gemma-4-E4B only)
           z_attn:l                input of o_proj, all heads side by side
           z_mlp:l                 input of down_proj: one entry is one MLP neuron
           in_attn:l   in_mlp:l    residual state that the block reads. An edit changes only what this block reads:
                                   the residual stream itself does not change.
All runs use eager attention and use_cache=False.
"""
import functools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, VLMCTX, W_ROOT, Runner, config, data  # noqa: E402
from gated_lib import CheckFailed, guarded, open_append, read_jsonl, write_csv  # noqa: E402,F401

sys.path.append(str(VLMCTX / "internals"))
from v1_data import mention, negation  # noqa: E402

# (candidates, comparison parts). Candidates that pass the gate go on to the neuron and path stages, in this order.
# Comparison parts get only the ablation. Depths follow RESULTS.md sections 10, 14e, 18a, 18d and 18e; Gemma-4-E4B
# groups are the Gemma-4-12B groups 24-28 and 29-35 at the same relative depth (x 42 / 48).
PARTS = {
    "gemma-4-12b-it": (["mlp:29-35"], ["mlp:24-28", "mlp:36-43"]),
    "gemma-4-e4b-it": (["attn:24", "attn:29", "mlp:25-31"], ["mlp:21-24", "attn:25-31"]),
    "qwen3-vl-8b-instruct": (["mlp:18-21", "attn:18-21"], ["mlp:22-26"]),
    "qwen3-vl-4b-instruct": (["mlp:24"], ["mlp:18-21", "mlp:22-26", "attn:18-21"]),
    "internvl3-8b-hf": (["attn:17"], ["mlp:14-16", "mlp:17-20"]),
}
KINDS = {("constructed", "orig"): "borrowed", ("erased", "blur"): "blurred", ("erased", "orig"): "present"}
SEED = 0
SMOKE = os.environ.get("PUSHBACK_SMOKE") == "1"   # a few cases, other output folder: tests the full path


def out_dir():
    d = W_ROOT / config.MODEL_SLUG / ("pushback_smoke" if SMOKE else "pushback")
    d.mkdir(parents=True, exist_ok=True)
    return d


def parts():
    if config.MODEL_SLUG not in PARTS:
        raise CheckFailed(f"no parts are defined for {config.MODEL_SLUG}")
    return PARTS[config.MODEL_SLUG]


def split_part(part):
    """'mlp:29-35' -> ('mlp', [29, ..., 35])"""
    block, span = part.split(":")
    lo, _, hi = span.partition("-")
    return block, list(range(int(lo), int(hi or lo) + 1))


def slug(part):
    return part.replace(":", "")


def passed_parts():
    """The candidates that passed the ablation gate (analyze_pushback.py --stage gate)."""
    p = out_dir() / "parts.json"
    if not p.exists():
        raise CheckFailed(f"{p} not found: run the gate stage first")
    return json.load(open(p))["passed"]


# ---------- cases ----------
def cases(split, per_kind=0, kinds=("borrowed", "blurred", "present"), per_present=0):
    """Cases of one split, sorted by photo. per_kind > 0 takes a seeded sample of each kind (per_present: of present)."""
    size = {k: 3 if SMOKE else per_present if k == "present" and per_present else per_kind for k in kinds}
    by = {k: {} for k in kinds}
    for line in open(DVK / "data" / "units.jsonl"):
        u = json.loads(line)
        kind = KINDS.get((u["source"], u["variant"]))
        if kind in by and u["cond"] == "none" and u["split"] == split:
            ok = not (kind != "present" and (u.get("d1") == "yes" or u.get("c1") in ("present", "ambiguous")))
            by[kind][u["item"]] = dict(id=f"{u['item']}|{u['variant']}", kind=kind, group="present" if kind == "present" else "absent",
                                       label_ok=ok, u=u, lccn=u["lccn"], x=u["x"], question=u["question"])
    out = []
    for k in kinds:
        cs = [by[k][i] for i in sorted(by[k])]
        if not cs:
            raise CheckFailed(f"no {k} cases in split {split}")
        out += random.Random(SEED).sample(cs, size[k]) if 0 < size[k] < len(cs) else cs
    return sorted(out, key=lambda c: (c["lccn"], c["id"]))


def prompt(case, cap):
    x = case["x"]
    text = {"none": lambda: "", "asserted": lambda: data.assertion(x), "mention": lambda: mention(x),
            "negated": lambda: negation(x), "neutral": lambda: "This is a photo."}[cap]()
    return data.prompt_text(text, case["question"])


def image(case, variant=None):
    from extract import render
    return render(case["u"] if variant is None else {**case["u"], "variant": variant})


# ---------- the model ----------
@functools.lru_cache(maxsize=1)
def engine():
    return Engine()


class Engine:
    def __init__(self):
        self.R = R = Runner()
        attn = R.model.config._attn_implementation
        if attn != "eager":
            raise CheckFailed(f"attention is {attn}; submit with DVK_ATTN=eager")
        for p in R.model.parameters():
            p.requires_grad_(False)
        self.layers, self.n_layers, self.dev = R.layers, R.n_layers, R.scorer.device
        l0 = self.layers[0]
        self.gemma = hasattr(l0, "post_feedforward_layernorm")  # norms after the blocks
        self.ple = getattr(l0, "post_per_layer_input_norm", None) is not None
        # Gemma multiplies the residual by a constant at the end of each layer
        self.scalar = [float(l.layer_scalar) if hasattr(l, "layer_scalar") else 1.0 for l in self.layers]

    def meta(self, **extra):
        r = subprocess.run(["git", "-C", str(DVK), "rev-parse", "HEAD"], capture_output=True, text=True)
        return dict(model=config.MODEL_ID, revision=str(getattr(self.R.model.config, "_commit_hash", None)),
                    commit=r.stdout.strip() if r.returncode == 0 else "unknown", attn="eager", seed=SEED, n_layers=self.n_layers,
                    torch=torch.__version__, transformers=__import__("transformers").__version__, **extra)

    # ---------- sites ----------
    def site(self, name):
        """(module, True if the site is its input)"""
        kind, l = name.split(":")
        L = self.layers[int(l)]
        return {"out_attn": lambda: (L.post_attention_layernorm if self.gemma else L.self_attn, False),
                "out_mlp": lambda: (L.post_feedforward_layernorm if self.gemma else L.mlp, False),
                "out_ple": lambda: (L.post_per_layer_input_norm, False),
                "z_attn": lambda: (L.self_attn.o_proj, True),
                "z_mlp": lambda: (L.mlp.down_proj, True),
                "in_attn": lambda: (L.input_layernorm, True),
                "in_mlp": lambda: (L.pre_feedforward_layernorm if self.gemma else L.post_attention_layernorm, True)}[kind]()

    def head_dim(self, l):
        return self.layers[l].self_attn.head_dim

    def n_heads(self, l):
        return self.layers[l].self_attn.o_proj.in_features // self.head_dim(l)

    def out_proj(self, block, l):
        return self.layers[l].self_attn.o_proj if block == "attn" else self.layers[l].mlp.down_proj

    def write_scale(self, block, l, z):
        """Per-position factor that turns an o_proj / down_proj output into what is added to the residual stream.
        Gemma has a norm there; its scale is taken from the full output of state z (n, d) and then kept fixed."""
        if not self.gemma:
            return 1.0
        norm = self.site(f"out_{block}:{l}")[0]
        y = z.float() @ self.out_proj(block, l).weight.float().T
        return norm.weight.float() * (y.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon).pow(-0.5)

    # ---------- forward ----------
    def positions(self, case, cap):
        """Positions in the unpadded sequence: n (suffix length), x (X tokens, from the suffix start), and full-sequence
        lists for the edge edits: caption, image, x."""
        p = prompt(case, cap)
        inputs, pos = self.R.build([p], [image(case)])
        row, S = pos[0], inputs["input_ids"].shape[1]
        s0 = row["suffix"][0]
        cap_pos = []
        if p.startswith("Caption:"):
            text = self.R.scorer.render(p, True)
            tail = self.R.tok(text[text.rfind(p):], add_special_tokens=False)["input_ids"]
            if inputs["input_ids"][0, S - len(tail):].tolist() != list(tail):
                raise CheckFailed("the caption tokens do not align with the prompt")
            cap_pos = list(range(S - len(tail), s0))
        return dict(n=S - s0, x=[i - s0 for i in row["x"]], caption=cap_pos, image=row["img"], x_full=row["x"])

    def run(self, prompt_, img, rows=({},), capture=(), blocks=None, on_weights=None, wrt=None):
        """One forward pass of the same prompt and image for each row.
        rows     one dict for each row: site -> fn(t), t = the states (n suffix positions, d); returns the new states
        capture  sites to return, after the edits: site -> (rows, n, d) float32 on the device
        blocks   one dict for each row: layer -> (heads or None for all, target positions). The suffix positions of
                 this row cannot attend to the targets in this layer (in these heads).
        wrt      tensors that the row functions return: also run the backward pass and put dL/d(tensor) in captured["grad"]
        Returns (L (rows,), captured)."""
        B = len(rows)
        inputs, pos = self.R.build([prompt_] * B, [img] * B)
        n = len(pos[0]["suffix"])
        S = inputs["input_ids"].shape[1]
        got, hooks = {}, []

        def edit(name, t):
            todo = [r for r in range(B) if name in rows[r]]
            if todo:
                t = t.clone()  # the residual stream may hold the same tensor
                for r in todo:
                    t[r, -n:] = rows[r][name](t[r, -n:].clone()).to(t.dtype)
            if name in capture:
                got[name] = t[:, -n:].detach().float()
            return t

        def add(name):
            mod, is_input = self.site(name)
            if is_input:
                hooks.append(mod.register_forward_pre_hook(lambda m, a: (edit(name, a[0]),) + tuple(a[1:])))
            else:
                hooks.append(mod.register_forward_hook(
                    lambda m, a, o: (edit(name, o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else edit(name, o)))

        def mask_hook(l):
            def hook(mod, args, kwargs):
                m = kwargs.get("attention_mask")
                if not (torch.is_tensor(m) and m.is_floating_point() and m.dim() == 4 and m.shape[-2:] == (S, S)):
                    raise CheckFailed(f"layer {l}: expected a float (B, 1, {S}, {S}) attention mask, got {type(m).__name__} "
                                      f"{tuple(getattr(m, 'shape', ()))}")
                m = m.expand(B, self.n_heads(l), S, S).clone()
                src = torch.arange(S - n, S, device=m.device)[None, :, None]
                for r in range(B):
                    if l in blocks[r]:
                        heads, targets = blocks[r][l]
                        h = torch.tensor(range(self.n_heads(l)) if heads is None else heads, device=m.device)[:, None, None]
                        m[r][h, src, torch.tensor(targets, device=m.device)[None, None, :]] = torch.finfo(m.dtype).min
                kwargs["attention_mask"] = m
                return args, kwargs
            return hook

        for name in dict.fromkeys([s for r in rows for s in r] + list(capture)):
            add(name)
        if blocks:
            for l in sorted({l for b in blocks for l in b}):
                hooks.append(self.layers[l].self_attn.register_forward_pre_hook(mask_hook(l), with_kwargs=True))
        if on_weights:
            for l in on_weights[0]:
                hooks.append(self.layers[l].self_attn.register_forward_hook(lambda m, a, o, l=l, fn=on_weights[1]: fn(l, o[1])))
        try:
            with torch.inference_mode() if wrt is None else torch.enable_grad():
                h = self.R.model.model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
                z = h @ self.R.Wyn.T.to(h.device)
                ny = len(self.R.yi)
                L = torch.logsumexp(z[:, :ny], -1) - torch.logsumexp(z[:, ny:], -1)
                if wrt is not None:  # before the hooks go: a checkpointed layer runs again in the backward pass
                    got["grad"] = torch.autograd.grad(L.sum(), wrt)
        finally:
            for k in hooks:
                k.remove()
        return L, got

    def scores(self, prompt_, img, configs, bs):
        """name -> L for named rows (name -> row dict), in batches."""
        names, out = list(configs), {}
        for b in range(0, len(names), bs):
            nb = names[b:b + bs]
            L, _ = self.run(prompt_, img, [configs[k] for k in nb])
            out.update({k: round(v, 4) for k, v in zip(nb, L.tolist())})
        return out


# ---------- edits of one site ----------
def zero(t):
    return torch.zeros_like(t)


def put(v):
    """Replace the states by v (n, d)."""
    return lambda t: v


def plus(v):
    return lambda t: t.float() + v


def put_idx(v, idx):
    """Replace only the entries idx of the last dimension by those of v (n, d)."""
    def fn(t):
        t = t.float()
        t[:, idx] = v[:, idx]
        return t
    return fn


def pos_types(n, x):
    """Position types of a suffix with n tokens and X at x: before X counted from the start, X, after X counted from
    the end. The words around X are the same in all questions."""
    return [f"a{i}" if i < x[0] else "x" if i <= x[-1] else f"e{n - i}" for i in range(n)]


# ---------- resumable output ----------
def loop(path, todo, fn, key="id"):
    """Write one JSON line fn(item) for each item that is not yet in the file. Returns all rows of these items."""
    path = Path(path)
    done = {r[key] for r in read_jsonl([path])} if path.exists() else set()
    left = [c for c in todo if c[key] not in done]
    print(f"[{config.MODEL_SLUG}] {path.name}: {len(todo)} cases, {len(left)} to do", flush=True)
    t0 = time.time()
    with open_append(path) as f:
        for k, c in enumerate(left):
            row = {key: c[key], **{q: c[q] for q in ("lccn", "kind", "group", "label_ok") if q in c}, **fn(c)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 20 == 0:
                v = (k + 1) / (time.time() - t0)
                print(f"  {k + 1}/{len(left)} {v:.3f} cases/s eta {(len(left) - k - 1) / v / 60:.1f} min", flush=True)
    want = {c[key] for c in todo}
    rows = [r for r in read_jsonl([path]) if r[key] in want]
    if len({r[key] for r in rows}) != len(want) or len(rows) != len(want):
        raise CheckFailed(f"{path}: {len(rows)} rows for {len(want)} cases")
    return rows


def freeze(path, obj):
    """Write a choice once. A later run must make the same choice."""
    if path.exists():
        if json.load(open(path)) != json.loads(json.dumps(obj)):
            raise CheckFailed(f"{path} holds another choice. Move {path.parent} away to start again.")
        return
    json.dump(obj, open(path, "w"), indent=1)


# ---------- statistics ----------
def boot(photo, num, den=None, n=1000):
    """Mean of num (or sum(num) / sum(den)) with a 95% CI. Resamples photos, seed 0. NaN entries are left out."""
    num = np.asarray(num, float)
    den = np.ones(len(num)) if den is None else np.asarray(den, float)
    keep = np.isfinite(num) & np.isfinite(den)
    num, den, photo = num[keep], den[keep], np.asarray(photo)[keep]
    if len(num) == 0:
        return dict(est=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    ids, inv = np.unique(photo, return_inverse=True)
    a, b = np.bincount(inv, num), np.bincount(inv, den)
    pick = np.random.default_rng(SEED).integers(0, len(ids), (n, len(ids)))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = a[pick].sum(1) / b[pick].sum(1)
        est = a.sum() / b.sum()
    lo, hi = np.nanpercentile(v, [2.5, 97.5]) if len(ids) > 1 else (float("nan"), float("nan"))
    return dict(est=round(float(est), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), n=len(num))
