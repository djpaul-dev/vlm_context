"""Push-back, part 1: is the effect real? Switch off each part in three ways (PUSHBACK.md, section 3).

  zero   the output of the part is 0 at the suffix positions (as in latecheck.py)
  mean   the output is its mean over train cases at the same type of position
  twin   the output is the one from the run without a caption, same photo and question

  --stage means          means over train cases -> means.pt
  --stage check          tests of the edit code against known answers, on a few val cases
  --stage ablate --split val|test    -> ablate_<split>.jsonl, resumable
"""
import argparse
import json

import torch

from pushback_lib import (SMOKE, W_ROOT, CheckFailed, cases, config, engine, guarded, image, loop, out_dir, parts, pos_types, prompt, put,
                          put_idx, read_jsonl, split_part, zero)

N_TRAIN = 100   # train cases of each kind for the means


def all_parts():
    cand, comp = parts()
    return cand + comp


def out_sites(part):
    block, ls = split_part(part)
    return [f"out_{block}:{l}" for l in ls]


def means():
    """Mean output for each position type. Each of the four cells {absent, present} x {none, asserted} has weight 1/4."""
    E = engine()
    sites = sorted({s for p in all_parts() for s in out_sites(p)})
    tot, cnt = {}, {}
    cs = cases("train", N_TRAIN)
    for k, c in enumerate(cs):
        img = image(c)
        P = E.positions(c, "none")
        types = pos_types(P["n"], P["x"])
        for cap in ("none", "asserted"):
            _, got = E.run(prompt(c, cap), img, capture=sites)
            for s in sites:
                for i, t in enumerate(types):
                    key = (s, t, c["group"], cap)
                    tot[key] = tot.get(key, 0) + got[s][0, i]
                    cnt[key] = cnt.get(key, 0) + 1
        if k % 50 == 0:
            print(f"  {k + 1}/{len(cs)}", flush=True)
    out = {}
    for s, t in {(k[0], k[1]) for k in tot}:
        cells = [tot[k] / cnt[k] for k in ((s, t, g, cap) for g in ("absent", "present") for cap in ("none", "asserted")) if k in tot]
        out.setdefault(s, {})[t] = torch.stack(cells).mean(0).cpu()
    torch.save(out, out_dir() / "means.pt")
    json.dump(E.meta(n_cases=len(cs)), open(out_dir() / "meta.json", "w"), indent=1)
    return f"means of {len(sites)} outputs over {len(cs)} cases"


def load_means():
    p = out_dir() / "means.pt"
    if not p.exists():
        raise CheckFailed(f"{p} not found: run --stage means first")
    return torch.load(p, weights_only=True)


def ablate(split, bs):
    E = engine()
    M = load_means()
    ps = all_parts()
    sites = sorted({s for p in ps for s in out_sites(p)})

    def one(c):
        img = image(c)
        P = E.positions(c, "none")
        types = pos_types(P["n"], P["x"])
        mean = {}
        for s in sites:
            lost = [t for t in types if t not in M[s]]
            if lost:
                raise CheckFailed(f"{c['id']}: no train mean for the position types {lost}")
            mean[s] = torch.stack([M[s][t] for t in types]).to(E.dev)
        _, twin = E.run(prompt(c, "none"), img, capture=sites)
        res = {}
        for cap in ("asserted", "none"):
            cfg = {"base": {}}
            for p in ps:
                cfg[f"{p}|zero"] = {s: zero for s in out_sites(p)}
                cfg[f"{p}|mean"] = {s: put(mean[s]) for s in out_sites(p)}
                if cap != "none":  # without a caption the twin swap changes nothing
                    cfg[f"{p}|twin"] = {s: put(twin[s][0]) for s in out_sites(p)}
            res[cap] = E.scores(prompt(c, cap), img, cfg, bs)
        return dict(L=res)

    rows = loop(out_dir() / f"ablate_{split}.jsonl", cases(split), one)
    return f"ablate {split}, {len(rows)} cases, {len(ps)} parts"


def check(bs):
    """Known answers. Differences are in L; rows of one batch are compared where this is possible."""
    from neuron_attr import attribution, z_sites
    from path_patch import input_gap
    E = engine()
    cand, _ = parts()
    cs = cases("val")
    cs = [c for kind in ("borrowed", "blurred", "present") for c in [c for c in cs if c["kind"] == kind][:4]]
    saved = {}
    for p in sorted((W_ROOT / config.MODEL_SLUG / "latecheck").glob("*/late*.jsonl")):
        for r in read_jsonl([p]):
            saved.setdefault(r["uid"], []).append(r["L"])
    same, moved, old, ig, gaps, leak = [], [], [], [], [], 0.0
    for c in cs:
        img, P = image(c), E.positions(c, "asserted")
        if P["n"] != E.positions(c, "none")["n"]:
            raise CheckFailed(f"{c['id']}: the question has another length with a caption")
        for part in cand:
            z, o = z_sites(part), out_sites(part)
            _, own = E.run(prompt(c, "asserted"), img, capture=z + o)
            _, twin = E.run(prompt(c, "none"), img, capture=z + o)
            every = {s: torch.arange(own[s].shape[-1], device=E.dev) for s in z}
            L = E.scores(prompt(c, "asserted"), img, {
                "base": {}, "own": {s: put(own[s][0]) for s in o}, "zero": {s: zero for s in o},
                "twin": {s: put(twin[s][0]) for s in o}, "twin_z": {s: put_idx(twin[s][0], every[s]) for s in z}}, max(bs, 4))
            same += [abs(L["own"] - L["base"]), abs(L["twin_z"] - L["twin"])]
            moved.append(abs(L["zero"] - L["base"]))
            for r in saved.get(f"{c['id']}|asserted", []):
                if part in r:
                    old.append(abs((r[part] - r["base"]) - (L["zero"] - L["base"])))
            _, total, _, _ = attribution(E, c, part)
            ig.append((round(total, 2), round(L["twin"] - L["base"], 2)))
        gaps.append(input_gap(E, c, cand[0]))
        l = split_part(cand[0])[1][0]
        seen = []
        E.run(prompt(c, "asserted"), img, blocks=[{l: ([0], P["caption"])}], on_weights=([l], lambda l_, w: seen.append(w.float())))
        w = seen[0][0]
        leak = max(leak, float(w[0, -P["n"]:, P["caption"]].max()))
        if float(w[1:, -P["n"]:, P["caption"]].max()) <= 0:
            raise CheckFailed("the block of one head also changes the other heads")
        print(f"  {c['id']} done", flush=True)
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    print(f"own outputs put back, and all neurons against the full output: median difference {med(same):.4f}, largest {max(same):.4f}")
    print(f"zero ablation changes L by {med(moved):.2f} (median)")
    print(f"zero ablation against the saved latecheck runs: {len(old)} pairs, median difference {med(old) if old else float('nan'):.2f}")
    print(f"block input, donor minus clean, not explained by the sum of all senders: median {med(gaps):.3f}, largest {max(gaps):.3f}")
    print(f"attention of a blocked head to the caption: {leak:.1e}")
    print(f"attribution, sum over all units against the real effect of the swap: {ig}")
    if med(same) > 0.3:  # the median: with bf16, one case can move by more only because the batch size is different
        raise CheckFailed("swaps that must be equal are not equal")
    if med(moved) < 0.05:
        raise CheckFailed("the ablation does not change L")
    if old and med(old) > 1.0:
        raise CheckFailed("the zero ablation does not agree with the saved latecheck runs")
    if med(gaps) > 0.5:  # exact in float32; bf16 rounding of the residual stream adds some error
        raise CheckFailed("the senders do not add up to the input of the receiver")
    if leak > 1e-6:
        raise CheckFailed("the blocked head still attends to the caption")
    if not old:
        print("WARNING: no saved latecheck run was found for these cases, so the old values were not compared")
    bad = sum(abs(a - b) > 0.5 * abs(b) for a, b in ig if abs(b) > 0.5)
    if bad > len(ig) / 2:
        print(f"WARNING: the attribution is not close to the real effect in {bad} of {len(ig)} cases. The rankings can be weak.")
    return f"check, {len(cs)} cases"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["means", "check", "ablate"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    guarded("PUSHBACK_ABLATE" + ("_SMOKE" if SMOKE else ""),
            {"means": means, "check": lambda: check(a.batch_size), "ablate": lambda: ablate(a.split, a.batch_size)}[a.stage])


if __name__ == "__main__":
    main()
