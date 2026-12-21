"""R1 step 3, Parity B: the R0 parity set through the harness with no edits.

Rach's instruction of 13 December: measure the gap between the eager harness and the sdpa
single-prompt scores of Parity A and report it, before holding it to any limit. So this script
asserts only that all 120 keys were scored and that the harness under sdpa reproduces Parity A
(a check of the harness code, not of the attention kernel).

The same model and the same inputs are scored under three settings, in this order:
  sdpa        DJ's default kernel everywhere; must reproduce Parity A's single-prompt scores
  text-eager  eager attention in the language model, sdpa in the vision tower (the harness default)
  eager       eager attention everywhere (the literal line of brief 8.1)
and then under text-eager once more, to see whether a repeated run gives the same numbers.

Output: internals/report/parity_harness.csv, one row per key.

    sbatch --gres=gpu:A6000:1 internals/slurm/gpu_py.sh internals/scripts/r1_parity_harness.py
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import harness as H  # noqa: E402
from vlm_context import data, perturb  # noqa: E402

CONDS, VARIANTS = ["none", "nonvisual", "answer"], ["orig", "erased"]
MODES = ["sdpa", "text-eager", "eager"]


def stats(diffs):
    a = sorted(abs(d) for d in diffs)
    return dict(n=len(a), median=statistics.median(a), mean=sum(a) / len(a), p90=a[int(0.9 * (len(a) - 1))], max=a[-1])


def line(name, mine, ref, keys):
    d = [mine[k]["ld"] - ref[k] for k in keys]
    s = stats(d)
    flips = sum((mine[k]["ld"] > 0) != (ref[k] > 0) for k in keys)
    print(f"{name:58s} median {s['median']:.4f}  mean {s['mean']:.4f}  p90 {s['p90']:.4f}  max {s['max']:.4f}  "
          f"signed mean {np.mean(d):+.4f} sd {np.std(d):.4f}  over 0.15: {sum(abs(x) > 0.15 for x in d)}  "
          f"over 0.5: {sum(abs(x) > 0.5 for x in d)}  answers that differ: {flips}")
    return s


@torch.inference_mode()
def main():
    print(f"free space on scratch: {H.require_free_space():.1f} GB")
    items = H.load_items()
    by_id = {it["id"]: it for it in items}
    ids = (REPO / "internals" / "parity_items.txt").read_text().split()
    assert ids == sorted(it["id"] for it in H.matched_items(items))[:20]
    keys = [f"{i}|{c}|{v}" for i in ids for c in CONDS for v in VARIANTS]
    with open(H.REPORT / "parity_env.csv") as f:
        pa = {r["key"]: r for r in csv.DictReader(f)}
    ld_a = {k: float(pa[k]["ld_mine"]) for k in keys}   # Parity A: DJ's scorer, sdpa, one prompt per call
    ld_dj = {k: float(pa[k]["ld_dj"]) for k in keys}    # DJ's published scores, batches of 8

    h = H.load(attn="sdpa")
    print(f"torch {torch.__version__} transformers {transformers.__version__} gpu={torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    inputs = {}
    for i in ids:
        it = by_id[i]
        img = H.open_image(it["lccn"])
        imgs = {"orig": img, "erased": perturb.blur_boxes(img, it["boxes"])}
        for c in CONDS:
            prompt = data.prompt_text(it["captions"][c], it["question"])
            for v in VARIANTS:
                inputs[f"{i}|{c}|{v}"] = h.make_inputs(prompt, imgs[v])
    print(f"built {len(inputs)} inputs in {time.time() - t0:.1f}s", flush=True)

    res, speed = {}, {}
    for mode in MODES + ["text-eager again"]:
        h.set_attn(mode.split()[0])
        h.run(inputs[keys[0]])  # warm-up
        torch.cuda.synchronize()
        t0 = time.time()
        res[mode] = {k: h.run(inputs[k]) for k in keys}
        torch.cuda.synchronize()
        speed[mode] = len(keys) / (time.time() - t0)
        print(f"{mode}: language model {h.lm.config._attn_implementation}, vision tower {h.core.visual.config._attn_implementation}; "
              f"{speed[mode]:.2f} passes per second (forward only)", flush=True)

    print("\n=== Parity B: absolute difference in log-odds over the 120 keys ===")
    s_self = line("harness under sdpa - Parity A (same kernel, code check)", res["sdpa"], ld_a, keys)
    s_h = line("eager harness (text-eager) - Parity A (sdpa, single)", res["text-eager"], ld_a, keys)
    s_e = line("eager everywhere - Parity A (sdpa, single)", res["eager"], ld_a, keys)
    line("eager everywhere - eager harness", res["eager"], {k: res["text-eager"][k]["ld"] for k in keys}, keys)
    s_rep = line("eager harness, second run - first run", res["text-eager again"], {k: res["text-eager"][k]["ld"] for k in keys}, keys)
    line("eager harness (text-eager) - DJ's published (batches of 8)", res["text-eager"], ld_dj, keys)
    line("Parity A (sdpa, single) - DJ's published, for reference", {k: dict(ld=ld_a[k]) for k in keys}, ld_dj, keys)
    print("\nby caption and image, eager harness - Parity A:")
    for c in CONDS:
        for v in VARIANTS:
            sub = [k for k in keys if k.endswith(f"|{c}|{v}")]
            d = [res["text-eager"][k]["ld"] - ld_a[k] for k in sub]
            print(f"  {c:10s} {v:7s} n={len(sub)} mean harness={np.mean([res['text-eager'][k]['ld'] for k in sub]):+7.3f} "
                  f"mean Parity A={np.mean([ld_a[k] for k in sub]):+7.3f} median|diff|={statistics.median(abs(x) for x in d):.4f} "
                  f"max={max(abs(x) for x in d):.4f}")
    worst = sorted(keys, key=lambda k: -abs(res["text-eager"][k]["ld"] - ld_a[k]))[:5]
    print("largest five, eager harness - Parity A:", [(k, round(res["text-eager"][k]["ld"], 4), ld_a[k]) for k in worst])
    top_same = sum(res["text-eager"][k]["top_token"] == res["sdpa"][k]["top_token"] for k in keys)
    print(f"top token equal under text-eager and sdpa: {top_same} of {len(keys)}")

    H.require_free_space()
    with open(H.REPORT / "parity_harness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "ld_parity_a", "ld_dj", "ld_harness_sdpa", "ld_harness", "ld_eager_everywhere", "diff_harness", "diff_eager_everywhere"])
        for k in keys:
            a = ld_a[k]
            w.writerow([k, a, ld_dj[k], round(res["sdpa"][k]["ld"], 4), round(res["text-eager"][k]["ld"], 4),
                        round(res["eager"][k]["ld"], 4), round(res["text-eager"][k]["ld"] - a, 4), round(res["eager"][k]["ld"] - a, 4)])
    print(f"wrote {H.REPORT / 'parity_harness.csv'}")

    print(f"\nchecks: rows == 120: {s_h['n'] == 120}; harness under sdpa equals Parity A within 1e-3: {s_self['max'] <= 1e-3}; "
          f"a second eager run equals the first within 1e-4: {s_rep['max'] <= 1e-4}")
    print(f"gap to report, eager harness against Parity A: median {s_h['median']:.4f}, max {s_h['max']:.4f} "
          f"(eager everywhere: median {s_e['median']:.4f}, max {s_e['max']:.4f}). No limit is applied to it.")
    assert s_h["n"] == 120
    assert s_self["max"] <= 1e-3, f"the harness under sdpa does not reproduce Parity A: max |diff| {s_self['max']:.4f}"
    print("PARITY B MEASURED")


if __name__ == "__main__":
    main()
