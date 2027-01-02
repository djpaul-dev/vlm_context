"""Push-back, part 3: what feeds the push-back parts? Path patching (PUSHBACK.md, section 5).

Clean run: X blurred, caption "There is a X.". A donor run changes one thing:
  image     the photo is not blurred, so X is present             (same text)
  caption   no caption                                            (same photo)
  mention   the caption is "The question is about a X."           (same photo)
A sender is an earlier attention block, MLP or head. The change of its output (donor minus clean) is added only to
what the receiver, the push-back part, reads. All other paths from the sender stay as in the clean run. The result
is the change of L. Senders inside the part itself are left out.

  --stage blocks   val: every earlier block, for the image and the caption donor -> path_blocks_<part>.jsonl
  --stage heads    val: every head of the strongest attention blocks             -> path_heads_<part>.jsonl
  --stage final    test: only the chosen senders, controls, and edge tests       -> path_final_<part>.jsonl
Each stage reads the choice of the one before it (path_picks_<part>.json).

Edge test: the chosen heads cannot attend from the suffix to the caption, the image or X in the question. The change
of their output is sent only to the receiver. For an attention part, its own edges are also blocked directly.
"""
import argparse
import random

import numpy as np
import torch

from pushback_lib import (SEED, SMOKE, CheckFailed, cases, engine, freeze, guarded, image, loop, out_dir, passed_parts, plus, prompt,
                          read_jsonl, slug, split_part)

N_BLOCKS, N_HEADS, N_FINAL = 60, 40, 130     # blurred cases
TOP_BLOCKS, TOP_LAYERS, TOP_HEADS, N_RAND = 4, 3, 8, 3
DONORS = {"image": ("asserted", "orig"), "caption": ("none", "blur"), "mention": ("mention", "blur")}
MAIN = ("image", "caption")
ORDER = {"attn": 0, "mlp": 1, "ple": 2}      # order of the blocks in one layer


def senders(E, part, own=False):
    """Blocks before the last layer of the part, as (block, layer). own = True keeps the blocks of the part."""
    block, ls = split_part(part)
    kinds = ["attn", "mlp"] + (["ple"] if E.ple else [])
    out = [(b, l) for l in range(ls[-1] + 1) for b in kinds if (l, ORDER[b]) < (ls[-1], ORDER[block])]
    return [s for s in out if own or not (s[0] == block and s[1] in ls)]


def deliver(E, part, deltas):
    """Row for Engine.run: add the deltas {(block, layer, ...): (n, d)} to the input of each receiver layer after them."""
    block, ls = split_part(part)
    row = {}
    for lr in ls:
        total = None
        for (b, l, *_), v in deltas.items():
            if (l, ORDER[b]) < (lr, ORDER[block]):
                f = 1.0
                for q in E.scalar[l:lr]:  # Gemma: the residual is scaled at the end of each layer
                    f *= q
                total = f * v if total is None else total + f * v
        if total is not None:
            row[f"in_{block}:{lr}"] = plus(total)
    return row


def outputs(E, prompt_, img, sites):
    L, got = E.run(prompt_, img, capture=sites)
    return float(L[0]), {s: v[0] for s, v in got.items()}


def input_gap(E, c, part):
    """Check: the input of the last receiver layer changes by the sum of all sender changes. Returns the relative error."""
    block, ls = split_part(part)
    ss, site, img = senders(E, part, own=True), f"in_{block}:{ls[-1]}", image(c)
    sites = [f"out_{b}:{l}" for b, l in ss] + [site]
    (_, a), (_, d) = (outputs(E, prompt(c, cap), img, sites) for cap in ("asserted", "none"))
    row = deliver(E, part, {(b, l): d[f"out_{b}:{l}"] - a[f"out_{b}:{l}"] for b, l in ss})
    real = d[site] - a[site]
    return float((row[site](torch.zeros_like(real)) - real).norm() / real.norm())


def block_deltas(E, c, ss, donors, extra=()):
    """(clean states, donor -> {sender: change}, donor -> all captured states, L of each run)"""
    sites = [f"out_{b}:{l}" for b, l in ss] + list(extra)
    L, clean = outputs(E, prompt(c, "asserted"), image(c), sites)
    base, delta, state = {"clean": round(L, 4)}, {}, {}
    for name in donors:
        cap, variant = DONORS[name]
        L, state[name] = outputs(E, prompt(c, cap), image(c, variant), sites)
        base[name] = round(L, 4)
        delta[name] = {(b, l): state[name][f"out_{b}:{l}"] - clean[f"out_{b}:{l}"] for b, l in ss}
    return clean, delta, state, base


def head_deltas(E, z0, z1, layers, only=None):
    """{('attn', l, h): change that head h writes to the residual stream}. z: site -> (n, heads x head_dim)."""
    out = {}
    for l in layers:
        s, hd = f"z_attn:{l}", E.head_dim(l)
        scale, W, dz = E.write_scale("attn", l, z0[s]), E.out_proj("attn", l).weight.float(), z1[s] - z0[s]
        for h in range(E.n_heads(l)):
            if only is None or (l, h) in only:
                ix = slice(h * hd, (h + 1) * hd)
                out[("attn", l, h)] = (dz[:, ix] @ W[:, ix].T) * scale
    return out


def tag(s):
    return ":".join(map(str, s))


def blocks(part, bs):
    E = engine()
    ss = senders(E, part)

    def one(c):
        _, delta, _, base = block_deltas(E, c, ss, MAIN)
        cfg = {"base": {}}
        for d in MAIN:
            cfg[f"{d}|total"] = deliver(E, part, delta[d])
            cfg.update({f"{d}|{tag(s)}": deliver(E, part, {s: v}) for s, v in delta[d].items()})
        return dict(runs=base, L=E.scores(prompt(c, "asserted"), image(c), cfg, bs))
    loop(out_dir() / f"path_blocks_{slug(part)}.jsonl", cases("val", N_BLOCKS, ("blurred",)), one)


def effects(stage, part):
    """config -> mean change of L"""
    p = out_dir() / f"path_{stage}_{slug(part)}.jsonl"
    rows = read_jsonl([p]) if p.exists() else []
    if not rows:
        raise CheckFailed(f"{p} not found: run --stage {stage} first")
    return {k: float(np.mean([r["L"][k] - r["L"]["base"] for r in rows])) for k in rows[0]["L"] if k != "base"}


def ranked(eff, donor, sign):
    """Senders of one donor, strongest first, in the direction of the total effect."""
    s = {k.split("|", 1)[1]: v * sign for k, v in eff.items() if k.startswith(donor + "|") and not k.endswith("|total")}
    return sorted(s, key=lambda k: -s[k])


def pick_blocks(part):
    eff = effects("blocks", part)
    out = {}
    for d in MAIN:
        sign = 1.0 if eff[f"{d}|total"] >= 0 else -1.0
        r = ranked(eff, d, sign)
        out[d] = dict(sign=sign, blocks=r[:TOP_BLOCKS], layers=sorted(int(s.split(":")[1]) for s in [s for s in r if s.startswith("attn")][:TOP_LAYERS]))
    return out


def heads(part, bs):
    E = engine()
    pick = pick_blocks(part)
    layers = sorted({l for d in MAIN for l in pick[d]["layers"]})
    if not layers:
        print(f"{part}: no attention block comes before it")
        return

    def one(c):
        clean, _, state, base = block_deltas(E, c, [], MAIN, [f"z_attn:{l}" for l in layers])
        cfg = {"base": {}}
        for d in MAIN:
            cfg.update({f"{d}|{tag(s)}": deliver(E, part, {s: v}) for s, v in head_deltas(E, clean, state[d], pick[d]["layers"]).items()})
        return dict(runs=base, L=E.scores(prompt(c, "asserted"), image(c), cfg, bs))
    loop(out_dir() / f"path_heads_{slug(part)}.jsonl", cases("val", N_HEADS, ("blurred",)), one)


def final(part, bs):
    E = engine()
    pick = pick_blocks(part)
    he = effects("heads", part)
    for d in MAIN:
        r = [tuple(map(int, s.split(":")[1:])) for s in ranked(he, d, pick[d]["sign"])]
        rest = r[TOP_HEADS:]
        pick[d]["heads"] = r[:TOP_HEADS]
        pick[d]["random"] = [random.Random(SEED + i).sample(rest, min(TOP_HEADS, len(rest))) for i in range(N_RAND)]
    freeze(out_dir() / f"path_picks_{slug(part)}.json", pick)
    ss = senders(E, part)
    block, ls = split_part(part)
    head_layers = sorted({l for d in MAIN for l in pick[d]["layers"]})
    top = {d: [tuple(h) for h in pick[d]["heads"]] for d in MAIN}

    def one(c):
        zs = [f"z_attn:{l}" for l in head_layers]
        clean, delta, state, base = block_deltas(E, c, ss, DONORS, zs)
        P, p, img = E.positions(c, "asserted"), prompt(c, "asserted"), image(c)
        targets = {"caption": P["caption"], "image": P["image"], "x": P["x_full"]}
        cfg = {"base": {}}
        for d in DONORS:
            cfg[f"{d}|total"] = deliver(E, part, delta[d])
            src = d if d in MAIN else "caption"  # the mention donor uses the senders chosen for the caption
            chosen = [(s.split(":")[0], int(s.split(":")[1])) for s in pick[src]["blocks"]]
            cfg.update({f"{d}|{tag(s)}": deliver(E, part, {s: delta[d][s]}) for s in chosen})
            cfg[f"{d}|blocks"] = deliver(E, part, {s: delta[d][s] for s in chosen})
            H = head_deltas(E, clean, state[d], pick[src]["layers"])
            for name, group in [("heads", top[src])] + [(f"random{i}", g) for i, g in enumerate(pick[src]["random"])]:
                if group:
                    cfg[f"{d}|{name}"] = deliver(E, part, {("attn", *h): H[("attn", *h)] for h in group})
        # edge test: block the edges of the chosen heads, and send the change of these heads to the receiver only
        for d in MAIN:
            by_layer = {l: [h for q, h in top[d] if q == l] for l in {q for q, _ in top[d]}}
            _, got = E.run(p, img, rows=[{}] * (len(targets) + 1), capture=[f"z_attn:{l}" for l in by_layer],
                           blocks=[{}] + [{l: (hs, t) for l, hs in by_layer.items()} for t in targets.values()])
            for i, t in enumerate(targets):
                H = head_deltas(E, {s: v[0] for s, v in got.items()}, {s: v[i + 1] for s, v in got.items()}, by_layer, set(top[d]))
                cfg[f"edge-{d}|{t}"] = deliver(E, part, H)
        res: dict = dict(runs=base, L=E.scores(p, img, cfg, bs))
        if block == "attn":  # the part's own edges, with and without the caption
            res["own"] = {}
            for cap in ("asserted", "none"):
                Q = E.positions(c, cap)
                t = {k: v for k, v in {"caption": Q["caption"], "image": Q["image"], "x": Q["x_full"]}.items() if v}
                L, _ = E.run(prompt(c, cap), img, rows=[{}] * (len(t) + 1), blocks=[{}] + [{l: (None, v) for l in ls} for v in t.values()])
                res["own"][cap] = {k: round(v, 4) for k, v in zip(["base", *t], L.tolist())}
        # where the chosen heads look: mean attention weight from the answer slot and from X
        look, all_top = {}, sorted(set(top["image"] + top["caption"]))

        def on_weights(l, w):
            for q, h in all_top:
                if q == l:
                    a = w[0, h].float()
                    look[f"{q}:{h}"] = {src: {t: round(float(a[ix][:, tg].sum(-1).mean()), 4) for t, tg in targets.items()}
                                        for src, ix in (("last", [a.shape[0] - 1]), ("x", P["x_full"]))}
        E.run(p, img, on_weights=(sorted({q for q, _ in all_top}), on_weights))
        return dict(**res, look=look)
    loop(out_dir() / f"path_final_{slug(part)}.jsonl", cases("test", N_FINAL, ("blurred",)), one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["blocks", "heads", "final"])
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    def go():
        ps = passed_parts()
        for p in ps:
            print(f"== {p}", flush=True)
            {"blocks": blocks, "heads": heads, "final": final}[a.stage](p, a.batch_size)
        return f"{a.stage}: " + (", ".join(ps) or "no part passed the gate, nothing to do")
    guarded("PATH_PATCH" + ("_SMOKE" if SMOKE else ""), go)


if __name__ == "__main__":
    main()
