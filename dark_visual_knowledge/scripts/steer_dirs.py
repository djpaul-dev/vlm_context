"""Step 1a: caption-push directions per layer, from TRAIN photos only (existing extract.py activations).

For a captioned unit u1 and its caption-free twin u0 (same item, same image variant), the caption
effect at layer l is delta = h_l(u1) - h_l(u0), using the mean-pooled suffix state (group 'suffix';
also 'x' for reference).

  false pairs: constructed orig/asserted (object absent, caption names it), erased blur/asserted
               (object blurred out, caption names it)
  true pairs:  erased orig/asserted and erased control/asserted (object visible, caption names it)

Directions (per layer, per group):
  push = mean(delta | false)                      the caption push when caption and image disagree
  conf = mean(delta | false) - mean(delta | true) the part of that push not shared with true captions
Saved with split-half cosines (photos split by lccn hash) as a stability check.

Output: <DVK_OUT>/<model>/steer/dirs.pt
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, W_ROOT, config  # noqa: E402
from dvk.store import load_acts  # noqa: E402

FALSE = [("constructed", "orig"), ("erased", "blur")]
TRUE = [("erased", "orig"), ("erased", "control")]
GROUPS = ("suffix", "x")


def main():
    units = [json.loads(l) for l in open(DVK / "data" / "units.jsonl")]
    by = {(u["item"], u["variant"], u["cond"]): u for u in units}
    pairs = {"false": [], "true": []}
    for u in units:
        if u["split"] != "train" or u["cond"] != "asserted":
            continue
        k = (u["source"], u["variant"])
        tag = "false" if k in FALSE else "true" if k in TRUE else None
        if tag and (u["item"], u["variant"], "none") in by:
            pairs[tag].append((by[(u["item"], u["variant"], "none")]["uid"], u["uid"], u["lccn"]))
    need = {x for v in pairs.values() for a, b, _ in v for x in (a, b)}
    print({k: len(v) for k, v in pairs.items()}, "units", len(need), flush=True)
    acts = load_acts(config.MODEL_SLUG, "main", groups=GROUPS, uids=need, dtype=torch.bfloat16, mmap=True)
    out = {"pairs": {k: len(v) for k, v in pairs.items()}}
    for g in GROUPS:
        sums, half = {}, {}
        for tag, ps in pairs.items():
            s = None
            hs = [None, None]
            n = [0, 0, 0]
            for a, b, lccn in ps:
                if a not in acts[g] or b not in acts[g]:
                    continue
                d = acts[g][b].float() - acts[g][a].float()  # (n_layers, H)
                s = d if s is None else s + d
                h = int(hashlib.md5(lccn.encode()).hexdigest(), 16) % 2
                hs[h] = d if hs[h] is None else hs[h] + d
                n[0] += 1
                n[1 + h] += 1
            sums[tag] = s / n[0]
            half[tag] = [hs[0] / n[1], hs[1] / n[2]]
            out[f"n_{g}_{tag}"] = n
        push = sums["false"]
        conf = sums["false"] - sums["true"]
        push_h = half["false"]
        conf_h = [half["false"][i] - half["true"][i] for i in range(2)]
        cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)  # noqa: E731
        out[g] = dict(push=push, conf=conf, true=sums["true"],
                      cos_half_push=cos(*push_h).tolist(), cos_half_conf=cos(*conf_h).tolist(),
                      cos_push_true=cos(push, sums["true"]).tolist(),
                      norm_push=push.norm(dim=-1).tolist(), norm_conf=conf.norm(dim=-1).tolist())
        print(g, "layer  |push| |conf| cos(push,true) half-cos push/conf")
        for li in range(push.shape[0]):
            print(f"  {li:2d} {out[g]['norm_push'][li]:8.2f} {out[g]['norm_conf'][li]:8.2f} "
                  f"{out[g]['cos_push_true'][li]:6.3f} {out[g]['cos_half_push'][li]:6.3f} {out[g]['cos_half_conf'][li]:6.3f}")
    d = W_ROOT / config.MODEL_SLUG / "steer"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(out, d / "dirs.pt")
    print("saved", d / "dirs.pt")


if __name__ == "__main__":
    main()
