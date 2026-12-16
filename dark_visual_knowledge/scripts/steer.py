"""Step 1b: steer captioned runs by subtracting a caption-push direction at the suffix positions.

No clean (caption-free) run is needed at test time: the direction is a fixed vector per layer from
TRAIN photos (steer_dirs.py). For config (dir, layer l, alpha):
    h_l[suffix positions] -= alpha * d_l
where d_l is the mean caption effect on the pooled suffix state ('push' or 'conf'). A random
direction with the same norm per layer ('rand', seed 0) is the control.

Units scored (captioned units only; L0 comes from the main extraction):
  false: constructed orig/asserted, erased blur/asserted
  true:  erased orig/asserted, natural_named orig/full
  side:  (--side) caption-free erased orig/none and constructed orig/none: what steering does with no caption

Output: <DVK_OUT>/<model>/steer/<name>/steer[.sK].jsonl, one row per unit with L for every config.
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

EVAL = {("constructed", "orig", "asserted"): "false", ("erased", "blur", "asserted"): "false",
        ("erased", "orig", "asserted"): "true", ("natural_named", "orig", "full"): "true"}
SIDE = {("erased", "orig", "none"): "side_present", ("constructed", "orig", "none"): "side_absent"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="val")
    ap.add_argument("--split", default="val")
    ap.add_argument("--layers", default="", help="comma list; default every 3rd layer, last excluded")
    ap.add_argument("--dirs", default="push,conf")
    ap.add_argument("--alphas", default="1,2")
    ap.add_argument("--rand-alphas", default="2")
    ap.add_argument("--configs", default="", help="explicit 'dir:layer:alpha,...' (overrides the grid)")
    ap.add_argument("--side", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    allu = load_units(str(DVK / "data" / "units.jsonl"), None, 0, args.split)
    full_by_item = {u["item"]: u["caption"] for u in allu if u["cond"] == "full"}
    keep = {**EVAL, **(SIDE if args.side else {})}
    units = [u for u in allu if (u["source"], u["variant"], u["cond"]) in keep]
    units.sort(key=lambda u: u["uid"])
    if args.limit:
        units = units[:args.limit]
    units = units[args.shard::args.nshards]
    out = W_ROOT / config.MODEL_SLUG / "steer" / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"steer.s{args.shard}.jsonl" if args.nshards > 1 else "steer.jsonl")
    done = {json.loads(l)["uid"] for l in open(path) if l.strip()} if path.exists() else set()
    todo = [u for u in units if u["uid"] not in done]
    print(f"[{config.MODEL_SLUG}] units={len(units)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return

    D = torch.load(W_ROOT / config.MODEL_SLUG / "steer" / "dirs.pt", weights_only=False)["suffix"]
    R = Runner()
    dev = R.scorer.device
    vecs = {"push": D["push"].to(dev), "conf": D["conf"].to(dev)}

    def add_rand(name):
        """rand = seed 0; randK = seed K; randcK = seed K scaled to |conf| instead of |push|."""
        if name in vecs or not name.startswith("rand"):
            return
        ref = "conf" if name.startswith("randc") else "push"
        seed = int((name[5:] if ref == "conf" else name[4:]) or 0)
        g = torch.Generator().manual_seed(seed)
        rnd = torch.randn(D["push"].shape, generator=g)
        vecs[name] = (rnd / rnd.norm(dim=-1, keepdim=True) * D[ref].norm(dim=-1, keepdim=True)).to(dev)

    if args.configs:
        configs = [(d, int(l), float(a)) for d, l, a in (c.split(":") for c in args.configs.split(","))]
    else:
        layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(3, R.n_layers - 1, 3))
        configs = [(d, l, float(a)) for d in args.dirs.split(",") for l in layers for a in args.alphas.split(",")]
        configs += [("rand", l, float(a)) for l in layers for a in args.rand_alphas.split(",") if a]
    configs = [("base", -1, 0.0)] + configs
    for c in configs:
        add_rand(c[0])
    key = lambda c: "base" if c[0] == "base" else f"{c[0]}:{c[1]}:{c[2]:g}"  # noqa: E731
    meta = dict(model=config.MODEL_ID, attn=R.model.config._attn_implementation, n_layers=R.n_layers,
                configs=[key(c) for c in configs], split=args.split, side=args.side,
                torch=torch.__version__, transformers=__import__("transformers").__version__)
    json.dump(meta, open(out / "meta.json", "w"))
    print(meta, flush=True)

    t0 = time.time()
    with open(path, "a") as f:
        for k, u in enumerate(todo):
            img = render(u)
            p = data.prompt_text(caption_text(u, R.tok, full_by_item), u["question"])
            res = {}
            for b in range(0, len(configs), args.batch_size):
                cb = configs[b:b + args.batch_size]
                inb, posb = R.build([p] * len(cb), [img] * len(cb))

                def patch(li, t, cb=cb, posb=posb):
                    for r, (d, lj, a) in enumerate(cb):
                        if d != "base" and lj == li:
                            ix = posb[r]["suffix"]
                            t[r, ix, :] -= (a * vecs[d][li]).to(t.dtype)

                o = R.forward_capture(inb, posb, [], layer_ids=[], patch=patch)
                for r, c in enumerate(cb):
                    res[key(c)] = round(o["L"][r].item(), 4)
            row = dict(uid=u["uid"], item=u["item"], source=u["source"], variant=u["variant"], cond=u["cond"],
                       split=u["split"], kind=keep[(u["source"], u["variant"], u["cond"])], L=res)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 20 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(todo)} {(k + 1) / el:.3f} u/s eta {(len(todo) - k - 1) / ((k + 1) / el) / 60:.1f} min", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
