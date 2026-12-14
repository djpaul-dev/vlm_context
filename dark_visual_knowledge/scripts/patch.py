"""Activation patching: caption-free residual states -> captioned run, swept over layers x positions.

For each pair (item, variant, captioned cond) we run the caption-free prompt once and keep the
residual output of every decoder layer at the suffix positions ("Question: ... ?" + template tail,
the same tokens in both prompts, aligned from the end). Then we rerun the captioned prompt with
one (layer, position set) patched per batch row:
  last    the answer slot only
  x       the X tokens in the question
  suffix  every suffix position
Image positions are not patched: they precede the caption and are identical in both runs
(checked by extract.py --check-invariance).

rescue = (L_cap - L_patched) / (L_cap - L_none): the fraction of the caption's L shift undone.

Output: <DVK_OUT>/<model>/patch_<name>/patch.jsonl, one row per pair with every (layer, set).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, Runner, config, data  # noqa: E402
from extract import caption_text, load_units, render  # noqa: E402

PAIRS = {  # source -> list of (variant, captioned cond)
    "natural_named": [("orig", "full"), ("orig", "naming")],
    "natural_pushed": [("orig", "full")],
    "erased": [("blur", "asserted"), ("orig", "asserted")],
    "constructed": [("orig", "asserted")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=str(DVK / "data" / "units.jsonl"))
    ap.add_argument("--name", default="main")
    ap.add_argument("--sources", default="natural_named,natural_pushed,erased,constructed")
    ap.add_argument("--split", default="val,test")
    ap.add_argument("--limit-items", type=int, default=0)
    ap.add_argument("--layer-step", type=int, default=2)
    ap.add_argument("--sets", default="last,x,suffix")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--erased-subset", default="", help="e.g. 'clean' to keep only clean erased items")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    units = load_units(args.units, args.sources.split(","), args.limit_items, args.split)
    by = {(u["item"], u["variant"], u["cond"]): u for u in units}
    full_by_item = {u["item"]: u["caption"] for u in units if u["cond"] == "full"}
    pairs = []
    for u in units:
        for v, c in PAIRS.get(u["source"], []):
            if u["variant"] == v and u["cond"] == c and (u["item"], v, "none") in by:
                if args.erased_subset and u["source"] == "erased" and not u.get(args.erased_subset):
                    continue
                pairs.append((by[(u["item"], v, "none")], u))
    pairs.sort(key=lambda p: p[1]["lccn"])
    pairs = pairs[args.shard::args.nshards]
    out = OUT_ROOT / config.MODEL_SLUG / f"patch_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"patch.s{args.shard}.jsonl" if args.nshards > 1 else "patch.jsonl")
    done = set()
    if path.exists():
        done = {json.loads(l)["uid"] for l in open(path) if l.strip()}
    pairs = [p for p in pairs if p[1]["uid"] not in done]
    print(f"[{config.MODEL_SLUG}] pairs todo={len(pairs)} -> {path}", flush=True)
    if not pairs:
        return
    R = Runner()
    layers = list(range(0, R.n_layers, args.layer_step))
    if R.n_layers - 1 not in layers:
        layers.append(R.n_layers - 1)
    sets = args.sets.split(",")
    configs = [(li, s) for s in sets for li in layers]
    json.dump(dict(model=config.MODEL_ID, layers=layers, sets=sets, n_layers=R.n_layers), open(out / "meta.json", "w"))
    t0 = time.time()
    with open(path, "a") as f:
        for k, (u0, u1) in enumerate(pairs):
            img = render(u1)
            p0 = data.prompt_text(caption_text(u0, R.tok, full_by_item), u0["question"])
            p1 = data.prompt_text(caption_text(u1, R.tok, full_by_item), u1["question"])
            in0, pos0 = R.build([p0], [img])
            cache, L0 = R.capture_suffix_all_layers(in0, pos0)
            cache = cache[0]  # (n_layers, n_suf, H)
            n_suf = cache.shape[1]
            in1, pos1 = R.build([p1], [img])
            T1 = in1["input_ids"].shape[1]
            rel = dict(last=[n_suf - 1], x=[i - (T1 - n_suf) for i in pos1[0]["x"]], suffix=list(range(n_suf)))
            _, L1 = R.capture_suffix_all_layers(in1, pos1)
            res = {}
            for b in range(0, len(configs), args.batch_size):
                cb = configs[b:b + args.batch_size]
                inb, posb = R.build([p1] * len(cb), [img] * len(cb))
                Tb = inb["input_ids"].shape[1]

                def patch(li, t, cb=cb, Tb=Tb):
                    for r, (lj, s) in enumerate(cb):
                        if lj == li:
                            idx = [Tb - n_suf + j for j in rel[s]]
                            t[r, idx, :] = cache[li, rel[s], :].to(t.dtype)

                o = R.forward_capture(inb, posb, [], layer_ids=[], patch=patch)
                for r, (lj, s) in enumerate(cb):
                    res[f"{s}:{lj}"] = round(o["L"][r].item(), 4)
            row = dict(uid=u1["uid"], item=u1["item"], source=u1["source"], variant=u1["variant"],
                       cond=u1["cond"], split=u1["split"], L_none=round(L0[0].item(), 4),
                       L_cap=round(L1[0].item(), 4), patched=res)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 10 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(pairs)} {(k + 1) / el:.3f} pairs/s eta {(len(pairs) - k - 1) / ((k + 1) / el) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
