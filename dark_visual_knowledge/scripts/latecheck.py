"""Step 2: which components produce Gemma's late-layer check? Zero-ablation at the suffix positions.

The logit lens (RESULTS section 4) shows a false caption pushing L up by +4..+5 at Gemma layers
29-35 and the push being undone before the output. If specific late components do that undoing,
removing them should raise L for FALSE captions (undo the check) more than for caption-free runs.

Configs (each a separate forward, batched over configs for one unit):
  attn:l      zero the attention block's contribution (post-attention-norm output) at suffix positions, layer l
  mlp:l       same for the MLP block
  head:l:h    zero head h's input to o_proj at suffix positions, layer l   (--heads-layers)
Only suffix positions (question + template tail) are edited; caption and image positions are not.

Units: false (constructed orig/asserted, erased blur/asserted), true (erased orig/asserted,
natural_named full), none (their caption-free twins: constructed orig/none, erased blur/none,
erased orig/none).

Output: <DVK_OUT>/<model>/latecheck/<name>/late[.sK].jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, W_ROOT, Runner, config, data  # noqa: E402
from extract import caption_text, load_units, render  # noqa: E402

KIND = {("constructed", "orig", "asserted"): "false", ("erased", "blur", "asserted"): "false",
        ("erased", "orig", "asserted"): "true", ("natural_named", "orig", "full"): "true",
        ("constructed", "orig", "none"): "none_absent", ("erased", "blur", "none"): "none_blur",
        ("erased", "orig", "none"): "none_present", ("natural_named", "orig", "none"): "none_present"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="layers")
    ap.add_argument("--split", default="val")
    ap.add_argument("--from-layer", type=int, default=-1, help="default n_layers//2")
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--blocks", default="attn,mlp")
    ap.add_argument("--heads-layers", default="", help="comma list of layers for per-head ablation")
    ap.add_argument("--groups", default="", help="joint ablations, e.g. 'mlp:32-43,attn:29-47' (block:first-last)")
    ap.add_argument("--kinds", default="", help="restrict kinds, comma list")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit-per-kind", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    allu = load_units(str(DVK / "data" / "units.jsonl"), None, 0, args.split)
    full_by_item = {u["item"]: u["caption"] for u in allu if u["cond"] == "full"}
    units = [u for u in allu if (u["source"], u["variant"], u["cond"]) in KIND]
    if args.kinds:
        ks = set(args.kinds.split(","))
        units = [u for u in units if KIND[(u["source"], u["variant"], u["cond"])] in ks]
    units.sort(key=lambda u: u["uid"])
    if args.limit_per_kind:
        seen, keep = {}, []
        for u in units:
            k = KIND[(u["source"], u["variant"], u["cond"])]
            if seen.get(k, 0) < args.limit_per_kind:
                keep.append(u)
                seen[k] = seen.get(k, 0) + 1
        units = keep
    units = units[args.shard::args.nshards]
    out = W_ROOT / config.MODEL_SLUG / "latecheck" / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"late.s{args.shard}.jsonl" if args.nshards > 1 else "late.jsonl")
    done = {json.loads(l)["uid"] for l in open(path) if l.strip()} if path.exists() else set()
    todo = [u for u in units if u["uid"] not in done]
    print(f"[{config.MODEL_SLUG}] units={len(units)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return

    R = Runner()
    nL = R.n_layers
    start = args.from_layer if args.from_layer >= 0 else nL // 2
    configs = [("base", -1, -1)]
    if args.groups:
        for gspec in args.groups.split(","):
            blk, rng_ = gspec.split(":")
            lo, hi = map(int, rng_.split("-"))
            configs.append((blk, (lo, hi), -1))
    elif args.heads_layers:
        for l in map(int, args.heads_layers.split(",")):
            att = R.layers[l].self_attn
            nh = att.o_proj.in_features // att.head_dim
            configs += [("head", l, h) for h in range(nh)]
    else:
        configs += [(b, l, -1) for b in args.blocks.split(",") for l in range(start, nL, args.layer_step)]
    def key(c):
        if c[0] == "base":
            return "base"
        if c[0] == "head":
            return f"head:{c[1]}:{c[2]}"
        if isinstance(c[1], tuple):
            return f"{c[0]}:{c[1][0]}-{c[1][1]}"
        return f"{c[0]}:{c[1]}"

    # module handles: output of the block that is added to the residual stream
    def attn_out_mod(layer):
        return getattr(layer, "post_attention_layernorm", None) if hasattr(layer, "post_feedforward_layernorm") else layer.self_attn

    def mlp_out_mod(layer):
        return getattr(layer, "post_feedforward_layernorm", None) or layer.mlp

    meta = dict(model=config.MODEL_ID, attn=R.model.config._attn_implementation, n_layers=nL, split=args.split,
                configs=[key(c) for c in configs],
                attn_module=type(attn_out_mod(R.layers[0])).__name__, mlp_module=type(mlp_out_mod(R.layers[0])).__name__,
                torch=torch.__version__, transformers=__import__("transformers").__version__)
    json.dump(meta, open(out / "meta.json", "w"))
    print(meta, flush=True)

    state = {}  # set per batch: cb, suffix positions

    def zero_rows(t, block, li):
        for r, (b, l, h) in enumerate(state["cb"]):
            if b == block and (l == li or (isinstance(l, tuple) and l[0] <= li <= l[1])):
                t[r, state["pos"][r], :] = 0

    hooks = []
    for li, layer in enumerate(R.layers):
        if li < start and not args.heads_layers and not args.groups:
            continue

        def ha(mod, a, o, li=li):
            t = o[0] if isinstance(o, tuple) else o
            zero_rows(t, "attn", li)

        def hm(mod, a, o, li=li):
            t = o[0] if isinstance(o, tuple) else o
            zero_rows(t, "mlp", li)

        def hh(mod, a, li=li):
            x = a[0]
            hd = R.layers[li].self_attn.head_dim
            for r, (b, l, h) in enumerate(state["cb"]):
                if b == "head" and l == li:
                    x[r, state["pos"][r], h * hd:(h + 1) * hd] = 0
            return (x,) + tuple(a[1:])

        hooks.append(attn_out_mod(layer).register_forward_hook(ha))
        hooks.append(mlp_out_mod(layer).register_forward_hook(hm))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(hh))

    t0 = time.time()
    try:
        with open(path, "a") as f:
            for k, u in enumerate(todo):
                img = render(u)
                p = data.prompt_text(caption_text(u, R.tok, full_by_item), u["question"])
                res = {}
                for b in range(0, len(configs), args.batch_size):
                    cb = configs[b:b + args.batch_size]
                    inb, posb = R.build([p] * len(cb), [img] * len(cb))
                    state["cb"], state["pos"] = cb, [r["suffix"] for r in posb]
                    o = R.forward_capture(inb, posb, [], layer_ids=[])
                    for r, c in enumerate(cb):
                        res[key(c)] = round(o["L"][r].item(), 4)
                row = dict(uid=u["uid"], item=u["item"], source=u["source"], variant=u["variant"], cond=u["cond"],
                           split=u["split"], kind=KIND[(u["source"], u["variant"], u["cond"])], L=res)
                f.write(json.dumps(row) + "\n")
                f.flush()
                if k % 20 == 0:
                    el = time.time() - t0
                    print(f"  {k + 1}/{len(todo)} {(k + 1) / el:.3f} u/s eta {(len(todo) - k - 1) / ((k + 1) / el) / 60:.1f} min", flush=True)
    finally:
        for h in hooks:
            h.remove()
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
