"""SAM3 check that each borrowed (absent) X is not visible in its photo. GPU, ~10 min.

    python scale/absent_check.py            # reads data/scale/absent_check_in.jsonl, writes absent_check.jsonl

For each (photo, X): SAM3 text detection with the full X and with its head noun; records the top score
of each. Rule fixed before running: absent_ok <=> max(top score full, top score head) < 0.3.
Rows with item "c1cal:..." are the original study's eye-checked borrowed X (c1 verdicts), for calibration.
Resumable by item.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

D = Path(__file__).resolve().parents[1] / "data" / "scale"
RAW = Path.home() / "fsa_expand" / "sam3_check" / "raw"
THR = 0.3


def main():
    rows = [json.loads(l) for l in open(D / "absent_check_in.jsonl")]
    outp = D / "absent_check.jsonl"
    done = {json.loads(l)["item"] for l in open(outp)} if outp.exists() else set()
    rows = sorted([r for r in rows if r["item"] not in done], key=lambda r: r["lccn"])
    print("todo", len(rows), flush=True)
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float32).to("cuda").eval()
    cur, ve = None, None
    with open(outp, "a") as f, torch.inference_mode():
        for i, r in enumerate(rows):
            if r["lccn"] != cur:
                img = Image.open(RAW / f"{r['lccn']}.img").convert("RGB")
                ve = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to("cuda").pixel_values)
                cur, W, H = r["lccn"], img.size[0], img.size[1]

            def top(text):
                ti = proc(text=text, return_tensors="pt").to("cuda")
                o = model(vision_embeds=ve, input_ids=ti.input_ids, attention_mask=ti.attention_mask)
                res = proc.post_process_object_detection(o, threshold=0.05, target_sizes=[(H, W)])[0]
                return round(float(res["scores"].max()), 4) if len(res["scores"]) else 0.0
            tf = top(r["x"])
            th = top(r["head"]) if r["head"] and r["head"] != r["x"].strip().lower() else tf
            r.update(top_full=tf, top_head=th, absent_ok=max(tf, th) < THR)
            f.write(json.dumps(r) + "\n")
            if i % 500 == 0:
                f.flush(); print(i, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
