"""Inpaint the object away on the 208 matched questions: SAM3 mask from the segment's boxes, dilated,
then LaMa. Control: the same mask shapes moved to the random control boxes used by `erase`, then
the same LaMa edit, so the control removes an equal area of something else.

Outputs (scratch, shareable): inpaint/<item>.png, inpaint/<item>_ctrl.png,
inpaint/masks/<item>.png, inpaint/masks/<item>_ctrl.png, inpaint/meta.jsonl. Resumable.
Usage (GPU): python scripts/inpaint.py [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config, data, extra, perturb  # noqa: E402

SAM_ID = "facebook/sam3"
LAMA_ID = "fashn-ai/LaMa"
DILATE = 0.015      # mask dilation radius, fraction of the image's long side
MIN_FILL = 0.02     # SAM mask covering < 2% of its box = segmentation failed -> use the whole box


def dilate(mask, r):
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    return F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)[0, 0].numpy() > 0.5


def lama_fill(lama, img, mask, dev):
    """img PIL RGB, mask bool HxW -> PIL RGB with the masked area inpainted."""
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    H, W = mask.shape
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect"); mp = F.pad(m, (0, pw, 0, ph))
    with torch.inference_mode():
        y = lama(xp.to(dev), mp.to(dev))[:, :, :H, :W].float().cpu().clamp(0, 1)
    y = y * m + x * (1 - m)  # keep every unmasked pixel exactly
    return Image.fromarray((y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    dev = "cuda"
    out = extra.INPAINT_DIR; (out / "masks").mkdir(parents=True, exist_ok=True)
    items = extra.matched(data.load_items())
    if a.limit:
        items = items[: a.limit]
    todo = [it for it in items if not (out / f"{it['id']}_ctrl.png").exists()]
    print(f"{len(items)} matched items, {len(todo)} to inpaint", flush=True)
    if not todo:
        return
    proc = Sam3TrackerProcessor.from_pretrained(SAM_ID)
    sam = Sam3TrackerModel.from_pretrained(SAM_ID, torch_dtype=torch.float32).to(dev).eval()
    lama = torch.jit.load(hf_hub_download(LAMA_ID, "big-lama.pt"), map_location=dev).eval()

    for n, it in enumerate(todo):
        img = Image.open(config.IMG_DIR / f"{it['lccn']}.jpg").convert("RGB")
        W, H = img.size
        boxes = [perturb.to_px(b, W, H) for b in it["boxes"]]
        inp = proc(images=img, input_boxes=[[list(map(float, b)) for b in boxes]], return_tensors="pt").to(dev)
        with torch.inference_mode():
            o = sam(**inp, multimask_output=False)
        masks = proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu())[0]  # (nbox, 1, H, W)
        masks = masks[:, 0].numpy() > 0.5
        r = max(3, round(DILATE * max(W, H)))
        obj = np.zeros((H, W), bool); ctrl = np.zeros((H, W), bool)
        cboxes, _ = perturb.control_boxes(it["boxes"], seed=f"{config.SEED}:{it['id']}")
        fallback = []
        for k, (b, m) in enumerate(zip(boxes, masks)):
            x0, y0, x1, y1 = b
            inbox = np.zeros((H, W), bool); inbox[y0:y1, x0:x1] = True
            m = m & inbox
            if m.sum() < MIN_FILL * (x1 - x0) * (y1 - y0):
                m = inbox; fallback.append(k)
            md = dilate(m, r)
            obj |= md
            # control: the same dilated shape, cut from a margin-padded window around box k,
            # pasted at control box k
            X0, Y0, X1, Y1 = max(0, x0 - r), max(0, y0 - r), min(W, x1 + r), min(H, y1 + r)
            patch = md[Y0:Y1, X0:X1]
            cx0, cy0, _, _ = perturb.to_px(cboxes[k], W, H)
            px0, py0 = cx0 - (x0 - X0), cy0 - (y0 - Y0)
            sx0, sy0 = max(0, -px0), max(0, -py0)
            ex, ey = min(patch.shape[1], W - px0), min(patch.shape[0], H - py0)
            ctrl[py0 + sy0 : py0 + ey, px0 + sx0 : px0 + ex] |= patch[sy0:ey, sx0:ex]
        lama_fill(lama, img, obj, dev).save(out / f"{it['id']}.png")
        Image.fromarray(obj.astype(np.uint8) * 255).save(out / "masks" / f"{it['id']}.png")
        lama_fill(lama, img, ctrl, dev).save(out / f"{it['id']}_ctrl.png")
        Image.fromarray(ctrl.astype(np.uint8) * 255).save(out / "masks" / f"{it['id']}_ctrl.png")
        box_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
        with open(out / "meta.jsonl", "a") as f:
            f.write(json.dumps(dict(item=it["id"], lccn=it["lccn"], x=it["x"], boxes=it["boxes"], control_boxes=cboxes,
                                    mask_frac=round(obj.mean(), 4), ctrl_mask_frac=round(ctrl.mean(), 4),
                                    mask_over_box=round(obj.sum() / box_area, 3), sam_fallback_boxes=fallback,
                                    dilate_px=r)) + "\n")
        if n % 20 == 0:
            print(f"  {n + 1}/{len(todo)} {it['id']} mask {obj.mean():.3f} ctrl {ctrl.mean():.3f} fallback {fallback}", flush=True)


if __name__ == "__main__":
    main()
