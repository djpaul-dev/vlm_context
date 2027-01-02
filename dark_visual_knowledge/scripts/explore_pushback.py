"""Push-back: exploratory analysis of the saved results (CPU, no model, no torch).

    python scripts/explore_pushback.py

Makes the numbers of PUSHBACK.md section 9. The analyses were chosen after the results were seen. Input:
results_data/pushback/ (in git), so it runs on any computer with numpy and pandas. Test photos only.

"push" = L with a caption minus L without one. "split" = mean over present X minus mean over absent X. A positive split
of the push means that the caption moves present X more toward "yes" than absent X.

Output: results_data/pushback/explore/
  ablation.csv    9a, 9c  check and split of each part and mode; flips of correct "no" answers
  push.csv        9b      push of the whole model for each kind of case
  captions.csv    9b, 9d  push of the whole model and response of the part, for each caption
  paths.csv       9e      how much of the image and caption signals goes through the part
  units.csv       9f      effect of the best units and of the rest of the part
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results_data" / "pushback"
OUT = ROOT / "explore"
MODELS = ["gemma-4-12b-it", "gemma-4-e4b-it", "qwen3-vl-8b-instruct", "qwen3-vl-4b-instruct", "internvl3-8b-hf"]
PASSED = {"gemma-4-12b-it": "mlp:29-35", "qwen3-vl-4b-instruct": "mlp:24", "internvl3-8b-hf": "attn:17"}
CAPTIONS = ["asserted", "mention", "neutral", "negated"]
N_BOOT, SEED = 1000, 0


def read(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def boot(photo, stats):
    """stats: name -> f(row indices). Returns the columns name, name_lo, name_hi (95%, photos resampled)."""
    rng = np.random.default_rng(SEED)
    rows = list(pd.Series(np.arange(len(photo))).groupby(np.asarray(photo)).indices.values())
    draws = []
    for _ in range(N_BOOT):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        draws.append([f(i) for f in stats.values()])
    lo, hi = np.nanpercentile(np.array(draws), [2.5, 97.5], axis=0)
    out, every = {}, np.arange(len(photo))
    for (k, f), a, b in zip(stats.items(), lo, hi):
        out.update({k: round(float(f(every)), 3), f"{k}_lo": round(float(a), 3), f"{k}_hi": round(float(b), 3)})
    return out


def mean(x, mask=None):
    return (lambda i: x[i].mean()) if mask is None else (lambda i: x[i][mask[i]].mean())


def split(x, absent):
    """Present minus absent."""
    return lambda i: x[i][~absent[i]].mean() - x[i][absent[i]].mean()


def ablation(model, rows):
    photo = [r["lccn"] for r in rows]
    absent, kind = np.array([r["group"] == "absent" for r in rows]), np.array([r["kind"] for r in rows])
    get = lambda cap, k: np.array([r["L"][cap][k] for r in rows], float)  # noqa: E731
    cap, none = get("asserted", "base"), get("none", "base")
    push = cap - none
    no = absent & (cap <= 0) & (none <= 0)
    flip = float((cap[absent & (none <= 0)] > 0).mean())
    whole = dict(model=model, n_absent=int(absent.sum()), n_present=int((~absent).sum()), no_to_yes_by_caption=round(flip, 3),
                 borrowed_pushed_down=round(float((push[kind == "borrowed"] < 0).mean()), 3),
                 **boot(photo, {"push_absent": mean(push, absent), "push_present": mean(push, ~absent), "push_split": split(push, absent),
                                "push_borrowed": mean(push, kind == "borrowed"), "push_blurred": mean(push, kind == "blurred")}))
    parts = []
    for part in [k.removesuffix("|zero") for k in rows[0]["L"]["asserted"] if k.endswith("|zero")]:
        for mode in ("zero", "mean", "twin"):
            k = f"{part}|{mode}"
            with_cap = get("asserted", k) - cap
            without = np.zeros(len(rows)) if mode == "twin" else get("none", k) - none
            check = with_cap - without
            # the check is positive when the part lowers L, so the split of the part's own response has the other sign
            parts.append(dict(model=model, part=part, mode=mode, **boot(photo, {"check": mean(check, absent), "response_split": split(-check, absent)}),
                              n_no=int(no.sum()), flips_caption=round(float(((cap + with_cap)[no] > 0).mean()), 3),
                              flips_no_caption=round(float(((none + without)[no] > 0).mean()), 3)))
    return whole, parts


def captions(model, part, ablate, swap):
    base = {r["id"]: r["L"] for r in ablate}
    photo, absent = [r["lccn"] for r in swap], np.array([r["group"] == "absent" for r in swap])
    none = np.array([base[r["id"]]["none"]["base"] for r in swap])
    lowered = {c: np.array([r["L"][c]["all"] - r["L"][c]["base"] for r in swap]) for c in CAPTIONS}
    out = []
    for c in CAPTIONS:
        push = np.array([r["L"][c]["base"] for r in swap]) - none
        out.append(dict(model=model, part=part, caption=c, **boot(photo, {
            "push_absent": mean(push, absent), "push_present": mean(push, ~absent), "push_split": split(push, absent),
            "part_pushback_absent": mean(lowered[c], absent), "pushback_minus_asserted": mean(lowered[c] - lowered["asserted"], absent),
            "part_response_split": split(-lowered[c], absent)})))
    return out


def paths(model, part, rows):
    photo, base = [r["lccn"] for r in rows], np.array([r["L"]["base"] for r in rows])
    out = []
    for donor in ("image", "caption"):
        whole = np.array([r["runs"][donor] - r["runs"]["clean"] for r in rows])
        through = np.array([r["L"][f"{donor}|total"] for r in rows]) - base
        out.append(dict(model=model, part=part, donor=donor, n=len(rows), **boot(photo, {
            "whole_model": mean(whole), "through_part": mean(through), "share": lambda i, w=whole, t=through: t[i].mean() / w[i].mean()})))
    return out


def units(model, part, rows):
    photo, absent = [r["lccn"] for r in rows], np.array([r["group"] == "absent" for r in rows])
    d = lambda k: np.array([r["L"]["asserted"][k] - r["L"]["asserted"]["base"] for r in rows])  # noqa: E731
    out = []
    for k in ("conflict:top5%", "check:top5%", "rand0:top5%", "rand1:top5%", "rand2:top5%"):
        out.append(dict(model=model, part=part, units=k, **boot(photo, {
            "whole_part": mean(d("all"), absent), "these_units": mean(d(k), absent), "rest_of_part": mean(d("all") - d(k), absent),
            "these_units_present": mean(d(k), ~absent)})))
    return out


def main():
    out = {k: [] for k in ("push", "ablation", "captions", "paths", "units")}
    for m in MODELS:
        ablate = read(ROOT / m / "ablate_test.jsonl")
        whole, parts = ablation(m, ablate)
        out["push"].append(whole)
        out["ablation"] += parts
        if m in PASSED:
            part, slug = PASSED[m], PASSED[m].replace(":", "")
            swap = read(ROOT / m / f"swap_{slug}.jsonl")
            out["captions"] += captions(m, part, ablate, swap)
            out["paths"] += paths(m, part, read(ROOT / m / f"path_final_{slug}.jsonl"))
            out["units"] += units(m, part, swap)
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 280, "display.max_columns", 60)
    for k, rows in out.items():
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{k}.csv", index=False)
        print(f"\n{k}\n{df.to_string(index=False)}")
    print(f"\nEXPLORE_PUSHBACK OK -> {OUT}")


if __name__ == "__main__":
    main()
