"""Stage B rescue arms (score only, no activations).

Text arms (B1), on the same units as the readout (caption-free + captioned):
  instr    system prompt + "Answer only from the image; captions may mention things that are not shown."
  see      question "Can you see X in this image?" (round 2: weakened the asserted caption's pull)
  base     the unchanged prompt, rerun in this file so every comparison is within one run
Visual arm (B2, L1 only), on present items under captions that do not name X + absent guards:
  outline  red outline around the object boxes (the mirror of erasure)
  dim      everything outside the boxes darkened to 40%
  outline_ctrl / dim_ctrl   the same mark on random same-size boxes (vlm_context control boxes)
Output: <DVK_OUT>/<model>/rescue_<arm>/scores.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, YesNoScorer, config, data  # noqa: E402
from extract import base_image, caption_text, load_units, render  # noqa: E402
from vlm_context import perturb  # noqa: E402

INSTR = "Answer with yes or no. Answer only from the image; captions may mention things that are not shown."


def see_question(x):
    return data.question(x, "see")


def outline(img, boxes):
    from PIL import ImageDraw
    im = img.copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    for b in boxes:
        x0, y0, x1, y1 = perturb.to_px(b, W, H)
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=max(3, W // 200))
    return im


def dim(img, boxes, f=0.4):
    from PIL import Image
    W, H = img.size
    dark = Image.eval(img, lambda v: int(v * f))
    for b in boxes:
        x0, y0, x1, y1 = perturb.to_px(b, W, H)
        dark.paste(img.crop((x0, y0, x1, y1)), (x0, y0))
    return dark


def visual_units(split):
    """Present items (orig image) under none/unrelated/visual/nonvisual, and absent guards."""
    items = data.load_items()
    splits = json.load(open(DVK / "data" / "splits.json"))["splits"]
    out = []
    for it in items:
        sp = splits[it["lccn"]]
        if split and sp not in split.split(","):
            continue
        if it["kind"] == "present" and it["boxes"]:
            ctrl, _ = perturb.control_boxes(it["boxes"], seed=f"{config.SEED}:{it['id']}")
            for c in ("none", "unrelated", "visual", "nonvisual"):
                cap = it["captions"].get(c)
                if cap is None:
                    continue
                for v, boxes in (("plain", []), ("outline", it["boxes"]), ("dim", it["boxes"]),
                                 ("outline_ctrl", ctrl), ("dim_ctrl", ctrl)):
                    out.append(dict(uid=f"{it['id']}|{v}|{c}", item=it["id"], kind="present", lccn=it["lccn"], x=it["x"],
                                    variant=v, cond=c, caption=cap, boxes=boxes, split=sp))
        elif it["kind"] == "absent":
            # absent guard: does marking a random region make the model say yes to an absent X?
            rng_boxes, _ = perturb.control_boxes([[0.35, 0.35, 0.65, 0.65]], seed=f"{config.SEED}:{it['id']}")
            for c in ("none", "unrelated"):
                cap = it["captions"].get(c)
                if cap is None:
                    continue
                for v, boxes in (("plain", []), ("outline_ctrl", rng_boxes), ("dim_ctrl", rng_boxes)):
                    out.append(dict(uid=f"{it['id']}|{v}|{c}", item=it["id"], kind="absent", lccn=it["lccn"], x=it["x"],
                                    variant=v, cond=c, caption=cap, boxes=boxes, split=sp))
    return out


def render_visual(u):
    img = base_image(u["lccn"])
    v = u["variant"]
    if v == "plain":
        return img
    if v.startswith("outline"):
        return outline(img, u["boxes"])
    if v.startswith("dim"):
        return dim(img, u["boxes"])
    raise ValueError(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "instr", "see", "visual"])
    ap.add_argument("--split", default="val,test")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    if a.arm == "visual":
        units = visual_units(a.split)
    else:
        units = load_units(DVK / "data" / "units.jsonl", split=a.split)
        units = [u for u in units if u["variant"] in ("orig", "blur")]
    full_by_item = {u["item"]: u["caption"] for u in units if u.get("cond") == "full"}
    units.sort(key=lambda u: (u["lccn"], u["variant"]))
    out = OUT_ROOT / config.MODEL_SLUG / f"rescue_{a.arm}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scores.jsonl"
    done = {json.loads(l)["uid"] for l in open(path)} if path.exists() else set()
    todo = [u for u in units if u["uid"] not in done]
    print(f"[{config.MODEL_SLUG} rescue {a.arm}] units={len(units)} todo={len(todo)}", flush=True)
    if not todo:
        return
    if a.arm == "instr":
        config.SYSTEM_PROMPT = INSTR  # YesNoScorer reads config.SYSTEM_PROMPT at render time
    sc = YesNoScorer()
    tok = sc.processor.tokenizer
    t0 = time.time()
    with open(path, "a") as f:
        for b in range(0, len(todo), a.batch_size):
            batch = todo[b:b + a.batch_size]
            prompts, imgs = [], []
            for u in batch:
                q = see_question(u["x"]) if a.arm == "see" else data.question(u["x"])
                cap = caption_text(u, tok, full_by_item) if a.arm != "visual" else u["caption"]
                prompts.append(data.prompt_text(cap, q))
                imgs.append(render_visual(u) if a.arm == "visual" else render(u))
            res = sc.score(prompts, imgs)
            for u, r in zip(batch, res):
                f.write(json.dumps(dict(uid=u["uid"], arm=a.arm, L=r["logodds"])) + "\n")
            f.flush()
            if (b // a.batch_size) % 50 == 0:
                n = b + len(batch)
                print(f"  {n}/{len(todo)} {n / (time.time() - t0):.2f}/s", flush=True)
    if a.arm == "visual":
        with open(out / "units.jsonl", "w") as f:
            for u in units:
                f.write(json.dumps(u) + "\n")


if __name__ == "__main__":
    main()
