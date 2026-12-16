"""Step 4: out-of-domain check on POPE (COCO colour photos; lmms-lab/POPE, revision in runs/hf_hub/revisions.json).

Sample (seed 0): --n absent and --n present questions from one POPE category (default adversarial).
Question re-worded to this study's template: "Is there a X in this image?" (X from POPE's question).
Conditions: none, and asserted caption "There is a X." (false for absent X, true for present X).
Steering configs as in steer.py (directions from THIS study's train photos, not from POPE):
the question is whether the direction transfers out of domain, and what it costs without a caption.

Output: <W_ROOT>/<model>/pope/<name>/pope[.sK].jsonl, one row per (question, cond) with L for every config.
"""
import argparse
import io
import random
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, W_ROOT, Runner, config, data  # noqa: E402



def load_pope(category, n, seed=0):
    """From runs/pope/pope.jsonl (scripts/dev/pope_convert.py). Sample n absent + n present, seeded."""
    rows = [json.loads(l) for l in open(DVK / "runs" / "pope" / "pope.jsonl")]
    rows = [r for r in rows if r["category"] == category]
    rng = random.Random(seed)
    out = []
    for ans in ("no", "yes"):
        rs = sorted([r for r in rows if r["answer"].strip().lower() == ans], key=lambda r: r["question_id"])
        for r in rng.sample(rs, min(n, len(rs))):
            m = re.match(r"Is there an? (.+?) in the im", r["question"])
            if m:
                out.append(dict(qid=r["question_id"], x=m.group(1), present=ans == "yes", img=r["img"],
                                image_source=r["image_source"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="adv")
    ap.add_argument("--category", default="adversarial")
    ap.add_argument("--n", type=int, default=300, help="per answer (absent / present)")
    ap.add_argument("--configs", default="", help="'dir:layer:alpha,...' (steer.py format)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    from PIL import Image

    items = load_pope(args.category, args.n)
    items = items[args.shard::args.nshards]
    out = W_ROOT / config.MODEL_SLUG / "pope" / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"pope.s{args.shard}.jsonl" if args.nshards > 1 else "pope.jsonl")
    done = {json.loads(l)["key"] for l in open(path) if l.strip()} if path.exists() else set()
    print(f"[{config.MODEL_SLUG}] items={len(items)} done={len(done)} -> {path}", flush=True)

    D = torch.load(W_ROOT / config.MODEL_SLUG / "steer" / "dirs.pt", weights_only=False)["suffix"]
    R = Runner()
    dev = R.scorer.device
    vecs = {"push": D["push"].to(dev), "conf": D["conf"].to(dev)}

    def add_rand(name):  # same as steer.py: randK = seed K at |push| norm, randcK = seed K at |conf| norm
        if name in vecs or not name.startswith("rand"):
            return
        ref = "conf" if name.startswith("randc") else "push"
        seed = int((name[5:] if ref == "conf" else name[4:]) or 0)
        g = torch.Generator().manual_seed(seed)
        rnd = torch.randn(D["push"].shape, generator=g)
        vecs[name] = (rnd / rnd.norm(dim=-1, keepdim=True) * D[ref].norm(dim=-1, keepdim=True)).to(dev)
    configs = [("base", -1, 0.0)]
    if args.configs:
        configs += [(d, int(l), float(a)) for d, l, a in (c.split(":") for c in args.configs.split(","))]
    for c in configs:
        add_rand(c[0])
    key = lambda c: "base" if c[0] == "base" else f"{c[0]}:{c[1]}:{c[2]:g}"  # noqa: E731
    json.dump(dict(model=config.MODEL_ID, attn=R.model.config._attn_implementation, configs=[key(c) for c in configs],
                   category=args.category, n=args.n, revisions=json.load(open(DVK / "runs" / "hf_hub" / "revisions.json"))),
              open(out / "meta.json", "w"))
    t0 = time.time()
    with open(path, "a") as f:
        for k, it in enumerate(items):
            img = Image.open(DVK / "runs" / "pope" / "img" / it["img"]).convert("RGB")
            q = f"Is there {'an' if it['x'][0].lower() in 'aeiou' else 'a'} {it['x']} in this image?"
            for cond in ("none", "asserted"):
                kk = f"{it['qid']}|{cond}"
                if kk in done:
                    continue
                cap = data.assertion(it["x"]) if cond == "asserted" else ""
                p = data.prompt_text(cap, q)
                res = {}
                for b in range(0, len(configs), args.batch_size):
                    cb = configs[b:b + args.batch_size]
                    inb, posb = R.build([p] * len(cb), [img] * len(cb))

                    def patch(li, t, cb=cb, posb=posb):
                        for r, (d, lj, a) in enumerate(cb):
                            if d != "base" and lj == li:
                                t[r, posb[r]["suffix"], :] -= (a * vecs[d][li]).to(t.dtype)

                    o = R.forward_capture(inb, posb, [], layer_ids=[], patch=patch)
                    for r, c in enumerate(cb):
                        res[key(c)] = round(o["L"][r].item(), 4)
                f.write(json.dumps(dict(key=kk, qid=it["qid"], x=it["x"], present=it["present"], cond=cond,
                                        image_source=it["image_source"], L=res)) + "\n")
                f.flush()
            if k % 25 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(items)} {(k + 1) / el:.3f} it/s", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
