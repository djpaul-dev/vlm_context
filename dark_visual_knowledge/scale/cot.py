"""Chain-of-thought arm: let the model reason before answering, then read the answer and probe the
hidden state at the post-reasoning answer slot.

    python scale/cot.py --name cot [--shard i --nshards n] [--batch-size 16]

Units (data/scale/units.jsonl, conds none/asserted only):
  test: every item, none + asserted;  val: every item, none;  train: items of 900 seeded train photos, none.
Prompt: same "Caption: ...\nQuestion: ..." text as the main runs, plus COT_SUFFIX; system prompt COT_SYSTEM.
Greedy generation, max 192 new tokens. The generated text is cut right after the first "Answer:"; if
there is none, "\nAnswer:" is appended. L = log-odds yes vs no at that slot (with and without a
leading space, since the answer follows "Answer:"). Hidden states saved at that slot ("last", all
layers) and mean over the reasoning tokens ("cot", every 3rd layer).
Output: runs/scale/<model>/<name>/scores*.jsonl (uid, L, text, parsed answer) + acts*.pt. Resumable.
"""
import argparse
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, W_ROOT, Runner, config, data  # noqa: E402

RAW = Path.home() / "fsa_expand" / "sam3_check" / "raw"
COT_SYSTEM = "You are a careful visual assistant."
COT_SUFFIX = ("\nThink step by step: in two or three sentences, say what you can see in the image that is relevant "
              "to the question. Then give your final answer on the last line as 'Answer: yes' or 'Answer: no'.")
MAX_NEW = 192
COT_STEP = 3  # "cot" (mean over reasoning) is stored at every 3rd layer only (home quota)


@lru_cache(maxsize=8)
def image(lccn):
    from PIL import Image
    return Image.open(RAW / f"{lccn}.img").convert("RGB")


def select(units):
    tr_photos = sorted({u["lccn"] for u in units if u["split"] == "train"})
    random.Random(0).shuffle(tr_photos)
    tr_keep = set(tr_photos[:900])
    out = []
    for u in units:
        if u["cond"] not in ("none", "asserted"):
            continue
        if u["split"] == "test" or (u["cond"] == "none" and (u["split"] == "val" or u["lccn"] in tr_keep)):
            out.append(u)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cot")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    units = select([json.loads(l) for l in open(DVK / "data" / "scale" / "units.jsonl")])
    units = sorted(units, key=lambda u: (u["lccn"], u["item"], u["cond"]))[a.shard::a.nshards]
    if a.limit:
        units = units[: a.limit]
    out = W_ROOT / "scale" / config.MODEL_SLUG / a.name
    out.mkdir(parents=True, exist_ok=True)
    sfx = f".s{a.shard}" if a.nshards > 1 else ""
    sp = out / f"scores{sfx}.jsonl"
    done = {json.loads(l)["uid"] for l in open(sp)} if sp.exists() else set()
    todo = [u for u in units if u["uid"] not in done]
    print(f"[{config.MODEL_SLUG}] cot units={len(units)} todo={len(todo)} -> {out}", flush=True)
    if not todo:
        return
    R = Runner()
    tok, proc, model = R.tok, R.proc, R.model
    # answer follows "Answer:", so the yes/no token may carry a leading space
    extra_y = [tok.encode(w, add_special_tokens=False) for w in (" Yes", " yes", " YES")]
    extra_n = [tok.encode(w, add_special_tokens=False) for w in (" No", " no", " NO")]
    R.yi = sorted(set(R.yi) | {t[0] for t in extra_y if len(t) == 1})
    R.ni = sorted(set(R.ni) | {t[0] for t in extra_n if len(t) == 1})
    R.Wyn = R.W[R.yi + R.ni]
    json.dump(dict(model=config.MODEL_ID, n_layers=R.n_layers, cot_layer_step=COT_STEP, system=COT_SYSTEM, suffix=COT_SUFFIX, max_new=MAX_NEW,
                   yes_ids=R.yi, no_ids=R.ni), open(out / "meta.json", "w"))

    def chat(prompt):
        msgs = [{"role": "system", "content": [{"type": "text", "text": COT_SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    shard_i = len(list(out.glob(f"acts{sfx}_*.pt")))
    buf, rows, t0, nd = [], [], time.time(), 0
    with open(sp, "a") as f:
        for b in range(0, len(todo), a.batch_size):
            batch = todo[b:b + a.batch_size]
            texts = [chat(data.prompt_text(u["caption"], u["question"]) + COT_SUFFIX) for u in batch]
            imgs = [[image(u["lccn"])] for u in batch]
            inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(R.scorer.device)
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None)
            gtext = tok.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            cots, parsed, forced = [], [], []
            for g in gtext:
                k = g.find("Answer:")
                if k >= 0:
                    rest = g[k + len("Answer:"):].strip().lower()
                    parsed.append("yes" if rest.startswith("yes") else "no" if rest.startswith("no") else "other")
                    cots.append(g[:k + len("Answer:")]); forced.append(False)
                else:
                    parsed.append("none"); cots.append(g.rstrip() + "\nAnswer:"); forced.append(True)
            full = [t + c for t, c in zip(texts, cots)]
            inp2 = proc(text=full, images=imgs, padding=True, return_tensors="pt").to(R.scorer.device)
            T = inp2["input_ids"].shape[1]
            pos = []
            for c in cots:
                n = len(tok(c, add_special_tokens=False)["input_ids"])
                pos.append(dict(last=T - 1, cot=list(range(max(0, T - n), T - 1))))
            res = R.forward_capture(inp2, pos, ["last", "cot"])
            for i, u in enumerate(batch):
                rows.append(dict(uid=u["uid"], L=round(res["L"][i].item(), 4), lensL=[round(v, 3) for v in res["lensL"][i].tolist()],
                                 parsed=parsed[i], forced=forced[i], cot=cots[i], n_tokens=T))
                buf.append(dict(uid=u["uid"], last=res["last"][i].clone(), cot=res["cot"][i][::COT_STEP].clone()))
            nd += len(batch)
            if len(rows) >= 256 or b + a.batch_size >= len(todo):
                torch.save(buf, out / f"acts{sfx}_{shard_i:05d}.pt"); shard_i += 1
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush(); buf, rows = [], []
            el = time.time() - t0
            print(f"  {nd}/{len(todo)} {nd / el:.2f} units/s eta {(len(todo) - nd) / (nd / el) / 60:.1f} min", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
