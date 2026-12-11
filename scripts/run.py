"""Run one experiment and append one JSON row per forward pass to <out>/<exp>.jsonl.

Experiments
  textonly   every question x caption, NO image (present + absent items)
  erase      image as-is / target object Gaussian-blurred / random same-size box blurred,
             under every caption (absent items: image as-is only)
  occlusion  blur-occlusion map: blur each cell of a GxG grid, record log-odds per cell
  answermap  AnswerMap (arXiv 2609.35247): K row bands + K column bands, log-odds per band
Round 3
  gradblur   object blurred at six strengths (extra.OBJ_BLUR_FRACS), present items
  globalblur whole image blurred at six strengths, the last a blank grey image, all items
  grey       object boxes filled flat grey / control boxes filled grey, present items
  inpaint    object inpainted away (SAM3 mask + LaMa) / same edit on a random region, matched items
  hardabsent caption-supported absent objects (data/hard_absent.jsonl), image as-is

--conds c1,c2    caption conditions to run (default: all of config.CONDITIONS; gradblur and
                 globalblur default to none,asserted). filler25..filler200 and fillernv are neutral
                 filler captions (extra.py), cut with the scored model's own tokenizer.
--name NAME      output file stem (default: the experiment name), e.g. erase_filler

--wording w1,w2  question wordings (config.WORDINGS); one output file per wording,
                 e.g. erase.jsonl (exist, the original wording) and erase.visible_def.jsonl.
                 The random-box control is only run for the original 'exist' wording.
Model: set VLMCTX_MODEL (default Qwen/Qwen3-VL-4B-Instruct); outputs go to outputs/<model>/.

Resumable: rows already in the output file are skipped, so a requeued job continues.
"""
import argparse
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config, data, extra, perturb  # noqa: E402


def map_subset(items, n, seed=config.SEED):
    """Present items with boxes, preferring ones where all caption conditions exist,
    at most one per photo first."""
    pres = [it for it in items if it["kind"] == "present" and it["boxes"]]
    full = [it for it in pres if all(it["captions"].get(c) is not None for c in config.CONDITIONS)]
    rest = [it for it in pres if it not in full]
    rng = random.Random(seed)
    rng.shuffle(full)
    rng.shuffle(rest)
    chosen, seen = [], set()
    for group in (full, rest):
        for it in group:  # one per photo first
            if it["lccn"] not in seen and len(chosen) < n:
                chosen.append(it); seen.add(it["lccn"])
    for it in full + rest:  # then fill up
        if len(chosen) >= n:
            break
        if it not in chosen:
            chosen.append(it)
    return chosen


CONDS = list(config.CONDITIONS)


def conds(it):
    return [(c, it["captions"][c]) for c in CONDS if it["captions"].get(c) is not None]


def make_jobs(exp, items, args, wording="exist"):
    tag = "" if wording == "exist" else f"|{wording}"  # keeps the original run's keys valid
    for it in items:
        base = dict(item=it["id"], kind=it["kind"], lccn=it["lccn"], x=it["x"], wording=wording)
        q = data.question(it["x"], wording)
        if exp == "textonly":
            for c, cap in conds(it):
                yield dict(base, key=f"{it['id']}|{c}|text{tag}", cond=c, variant="text",
                           prompt=data.prompt_text(cap, q), image=None)
        elif exp == "erase":
            variants = [("orig", ("orig",))]
            ctrl_info = {}
            if it["kind"] == "present" and it["boxes"]:
                variants.append(("erased", ("blur", it["boxes"])))
                if wording == "exist":  # control only for the original wording
                    ctrl, ov = perturb.control_boxes(it["boxes"], seed=f"{config.SEED}:{it['id']}")
                    variants.append(("control", ("blur", ctrl)))
                    ctrl_info = dict(control_boxes=ctrl, control_overlap=round(ov, 4))
            for c, cap in conds(it):
                for v, spec in variants:
                    yield dict(base, **ctrl_info, key=f"{it['id']}|{c}|{v}{tag}", cond=c, variant=v,
                               prompt=data.prompt_text(cap, q), image=spec)
        elif exp == "occlusion":
            G = args.grid
            for c, cap in conds(it):
                p = data.prompt_text(cap, q)
                yield dict(base, key=f"{it['id']}|{c}|orig{tag}", cond=c, variant="orig", prompt=p, image=("orig",))
                for i in range(G):
                    for j in range(G):
                        yield dict(base, key=f"{it['id']}|{c}|cell{G}_{i}_{j}{tag}", cond=c,
                                   variant=f"cell{G}_{i}_{j}", prompt=p,
                                   image=("blur", [perturb.cell_box(G, i, j)]))
        elif exp == "gradblur":
            for c, cap in conds(it):
                p = data.prompt_text(cap, q)
                for k, frac in enumerate(extra.OBJ_BLUR_FRACS):
                    yield dict(base, key=f"{it['id']}|{c}|oblur{k}{tag}", cond=c, variant=f"oblur{k}",
                               blur_frac=frac, prompt=p, image=("objblur", it["boxes"], frac))
        elif exp == "globalblur":
            for c, cap in conds(it):
                p = data.prompt_text(cap, q)
                for k, lev in enumerate(extra.GLOBAL_BLUR):
                    yield dict(base, key=f"{it['id']}|{c}|gblur{k}{tag}", cond=c, variant=f"gblur{k}",
                               blur_level=str(lev), prompt=p, image=("gblur", lev))
        elif exp == "grey":
            ctrl, ov = perturb.control_boxes(it["boxes"], seed=f"{config.SEED}:{it['id']}")
            for c, cap in conds(it):
                p = data.prompt_text(cap, q)
                yield dict(base, key=f"{it['id']}|{c}|grey{tag}", cond=c, variant="grey", prompt=p,
                           image=("grey", it["boxes"]))
                yield dict(base, key=f"{it['id']}|{c}|greyctrl{tag}", cond=c, variant="greyctrl", prompt=p,
                           image=("grey", ctrl), control_boxes=ctrl, control_overlap=round(ov, 4))
        elif exp == "inpaint":
            for c, cap in conds(it):
                p = data.prompt_text(cap, q)
                for v, f in (("inpaint", f"{it['id']}.png"), ("inpaintctrl", f"{it['id']}_ctrl.png")):
                    yield dict(base, key=f"{it['id']}|{c}|{v}{tag}", cond=c, variant=v, prompt=p,
                               image=("file", str(extra.INPAINT_DIR / f)))
        elif exp == "hardabsent":
            for c, cap in conds(it):
                yield dict(base, source=it.get("source"), key=f"{it['id']}|{c}|orig{tag}", cond=c,
                           variant="orig", prompt=data.prompt_text(cap, q), image=("orig",))
        elif exp == "answermap":
            K = args.bands
            for c, cap in conds(it):
                p = data.prompt_text(cap, q)
                for axis in ("row", "col"):
                    for k in range(K):
                        yield dict(base, key=f"{it['id']}|{c}|{axis}{K}_{k}{tag}", cond=c,
                                   variant=f"{axis}{K}_{k}", prompt=p, image=("band", K, k, axis))


@lru_cache(maxsize=64)
def base_image(lccn):
    from PIL import Image
    return Image.open(config.IMG_DIR / f"{lccn}.jpg").convert("RGB")


def render_image(lccn, spec):
    img = base_image(lccn)
    if spec[0] == "orig":
        return img
    if spec[0] == "blur":
        return perturb.blur_boxes(img, spec[1])
    if spec[0] == "objblur":
        _, boxes, frac = spec
        if frac == 0:
            return img
        return perturb.blur_boxes(img, boxes, strength=perturb.BLUR_STRENGTH * frac,
                                  min_radius=perturb.MIN_RADIUS * frac)
    if spec[0] == "gblur":
        return perturb.global_blur(img, spec[1])
    if spec[0] == "grey":
        return perturb.grey_boxes(img, spec[1])
    if spec[0] == "file":
        from PIL import Image
        return Image.open(spec[1]).convert("RGB")
    if spec[0] == "band":
        _, K, k, axis = spec
        return perturb.band(img, K, k, axis)
    raise ValueError(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["textonly", "erase", "occlusion", "answermap", "gradblur",
                                                       "globalblur", "grey", "inpaint", "hardabsent"])
    ap.add_argument("--conds", default="", help="comma list of caption conditions (default: all)")
    ap.add_argument("--name", default="", help="output file stem (default: the experiment name)")
    ap.add_argument("--out", default=str(config.OUT_DIR))
    ap.add_argument("--limit", type=int, default=0, help="only the first N present items (+ their absent partners)")
    ap.add_argument("--map-items", type=int, default=150, help="items for occlusion/answermap")
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--bands", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--wording", default="exist", help="comma list of " + ",".join(config.WORDINGS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    global CONDS
    if args.conds:
        CONDS = args.conds.split(",")
    elif args.exp in ("gradblur", "globalblur"):
        CONDS = ["none", "asserted"]
    items = extra.load_jsonl(extra.HARD_ABSENT) if args.exp == "hardabsent" else data.load_items()
    if args.exp == "hardabsent" and not args.conds:
        CONDS = list(dict.fromkeys(c for it in items for c in it["captions"]))
    for it in items:  # 'asserted' caption: "There is a X." (true if present, false if absent)
        it["captions"]["asserted"] = data.assertion(it["x"])
    if any(c in extra.FILLER_CONDS for c in CONDS):
        from transformers import AutoTokenizer
        fixed = extra.add_filler_captions(items, AutoTokenizer.from_pretrained(config.MODEL_ID))
        for k, v in fixed.items():
            print(f"  {k}: {v!r}", flush=True)
    if args.exp in ("gradblur", "grey"):
        items = [it for it in items if it["kind"] == "present" and it["boxes"]]
    if args.exp == "inpaint":
        items = [it for it in extra.matched(items) if (extra.INPAINT_DIR / f"{it['id']}.png").exists()]
    if args.exp in ("occlusion", "answermap"):
        items = map_subset(items, args.limit or args.map_items)
    elif args.limit:
        keep = {it["id"].rsplit("_", 1)[0] for it in items if it["kind"] == "present"}
        keep = set(sorted(keep)[: args.limit])
        items = [it for it in items if it["id"].rsplit("_", 1)[0] in keep]
    items = items[args.shard :: args.nshards]

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".shard{args.shard}" if args.nshards > 1 else ""
    plan = []  # (output path, jobs) per wording
    for wording in args.wording.split(","):
        assert wording in config.WORDINGS, wording
        wtag = "" if wording == "exist" else f".{wording}"
        out_path = out_dir / f"{args.name or args.exp}{wtag}{suffix}.jsonl"
        done = set()
        if out_path.exists() and out_path.stat().st_size:
            with open(out_path, "rb+") as f:  # a job killed mid-write (burst preemption) leaves a
                f.seek(-1, 2)                  # half line: end it so new rows start on a fresh line
                if f.read(1) != b"\n":
                    f.write(b"\n")
            with open(out_path) as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["key"])
                    except (json.JSONDecodeError, KeyError):
                        pass  # partial last line from a killed job
        jobs = [j for j in make_jobs(args.exp, items, args, wording) if j["key"] not in done]
        print(f"[{config.MODEL_SLUG} {args.exp} {wording}] items={len(items)} todo={len(jobs)} "
              f"already_done={len(done)} -> {out_path}", flush=True)
        if jobs:
            plan.append((out_path, jobs))
    if not plan:
        return

    import torch
    from vlm_context.model import YesNoScorer
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    scorer = YesNoScorer()

    bs = args.batch_size
    for out_path, jobs in plan:
        t0 = time.time()
        with open(out_path, "a") as f:
            for b in range(0, len(jobs), bs):
                batch = jobs[b : b + bs]
                imgs = None
                if batch[0]["image"] is not None:
                    imgs = [render_image(j["lccn"], j["image"]) for j in batch]
                res = scorer.score([j["prompt"] for j in batch], imgs)
                for j, r in zip(batch, res):
                    row = {k: v for k, v in j.items() if k not in ("image", "prompt")}
                    f.write(json.dumps({**row, **r}) + "\n")
                f.flush()
                n = b + len(batch)
                if (b // bs) % 25 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f"  {out_path.name} {n}/{len(jobs)}  {n / el:.2f} passes/s  "
                          f"eta {(len(jobs) - n) / (n / el) / 60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
