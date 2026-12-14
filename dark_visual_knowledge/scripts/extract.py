"""Forward every unit once; save L, the logit-lens L at every layer, and mean-pooled hidden states.

Per unit (bf16, every layer): last (answer slot), x (X tokens in the question), suffix (mean over
the question + template tail). For cond == none only (image positions cannot see the caption):
img (mean over image tokens) and box (mean over image tokens inside the object boxes; Qwen only).
--check-invariance additionally saves img for captioned units, to test that claim.

Output: <DVK_OUT>/<model>/<name>/scores.jsonl and acts_XXXXX.pt (resumable by uid).
"""
import argparse
import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, Runner, config, data, extra  # noqa: E402
from vlm_context import perturb  # noqa: E402


@lru_cache(maxsize=16)
def base_image(lccn):
    from PIL import Image
    return Image.open(config.IMG_DIR / f"{lccn}.jpg").convert("RGB")


def render(u):
    from PIL import Image
    img = base_image(u["lccn"])
    v = u["variant"]
    if v == "orig":
        return img
    if v == "blur":
        return perturb.blur_boxes(img, u["boxes"])
    if v == "control":
        return perturb.blur_boxes(img, u["ctrl_boxes"])
    if v == "grey":
        return perturb.grey_boxes(img, u["boxes"])
    if v == "inpaint":
        return Image.open(extra.INPAINT_DIR / f"{u['item']}.png").convert("RGB")
    raise ValueError(v)


def caption_text(u, tok, full_by_item, sysmsg=None):
    c = u["caption"]
    if c == "FILLER:full":
        c = extra.filler(tok, extra.n_tokens(tok, full_by_item[u["item"]]))
    return c


def load_units(path, sources=None, limit_items=0, split=None):
    us = [json.loads(l) for l in open(path)]
    if sources:
        us = [u for u in us if u["source"] in sources]
    if split:
        us = [u for u in us if u["split"] in split.split(",")]
    if limit_items:
        keep = []
        for src in dict.fromkeys(u["source"] for u in us):
            ids = list(dict.fromkeys(u["item"] for u in us if u["source"] == src))[:limit_items]
            keep += ids
        keep = set(keep)
        us = [u for u in us if u["item"] in keep]
    return us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=str(DVK / "data" / "units.jsonl"))
    ap.add_argument("--name", default="main")
    ap.add_argument("--sources", default="")
    ap.add_argument("--split", default="")
    ap.add_argument("--limit-items", type=int, default=0, help="first N items per source (pilot)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--check-invariance", action="store_true")
    ap.add_argument("--no-acts", action="store_true", help="scores + lens only")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    units = load_units(args.units, args.sources.split(",") if args.sources else None, args.limit_items, args.split)
    units = sorted(units, key=lambda u: (u["lccn"], u["variant"], u["item"], u["cond"]))
    full_by_item = {u["item"]: u["caption"] for u in units if u["cond"] == "full"}  # before sharding
    units = units[args.shard::args.nshards]
    out = OUT_ROOT / config.MODEL_SLUG / args.name
    out.mkdir(parents=True, exist_ok=True)
    sfx = f".s{args.shard}" if args.nshards > 1 else ""
    score_path = out / f"scores{sfx}.jsonl"
    done = set()
    if score_path.exists():
        for l in open(score_path):
            try:
                done.add(json.loads(l)["uid"])
            except Exception:
                pass
    todo = [u for u in units if u["uid"] not in done]
    print(f"[{config.MODEL_SLUG}] units={len(units)} todo={len(todo)} -> {out}", flush=True)
    if not todo:
        return
    R = Runner()
    meta = dict(model=config.MODEL_ID, attn=R.model.config._attn_implementation, n_layers=R.n_layers, torch=torch.__version__,
                transformers=__import__("transformers").__version__,
                revision=str(getattr(R.model.config, "_commit_hash", None)))
    json.dump(meta, open(out / "meta.json", "w"))
    print(meta, flush=True)
    tok = R.tok
    shard_i = len(list(out.glob(f"acts{sfx}_*.pt")))
    buf, rows, t0, nd = [], [], time.time(), 0
    bs = args.batch_size
    with open(score_path, "a") as f:
        for b in range(0, len(todo), bs):
            batch = todo[b:b + bs]
            prompts = [data.prompt_text(caption_text(u, tok, full_by_item), u["question"]) for u in batch]
            imgs = [render(u) for u in batch]
            inputs, pos = R.build(prompts, imgs)
            R.box_positions(inputs, pos, [u["boxes"] for u in batch])
            groups = ["last", "x", "suffix", "img", "box"]
            res = R.forward_capture(inputs, pos, groups)
            for i, u in enumerate(batch):
                row = dict(uid=u["uid"], L=round(res["L"][i].item(), 4),
                           lensL=[round(v, 3) for v in res["lensL"][i].tolist()],
                           n_img=len(pos[i].get("img", [])), n_box=len(pos[i].get("box", [])),
                           n_tokens=int(inputs["input_ids"].shape[1]))
                rows.append(row)
                if not args.no_acts:
                    keep = ["last", "x", "suffix"]
                    if u["cond"] == "none" or args.check_invariance:
                        keep += ["img", "box"]
                    buf.append(dict(uid=u["uid"], **{g: res[g][i].clone() for g in keep}))
            nd += len(batch)
            if len(rows) >= 400 or b + bs >= len(todo):
                if buf:  # activations first, then their score rows: a kill never leaves scores without acts
                    torch.save(buf, out / f"acts{sfx}_{shard_i:05d}.pt")
                    shard_i += 1
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                buf, rows = [], []
            if (b // bs) % 20 == 0:
                el = time.time() - t0
                print(f"  {nd}/{len(todo)} {nd / el:.2f} units/s eta {(len(todo) - nd) / (nd / el) / 60:.1f} min", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
