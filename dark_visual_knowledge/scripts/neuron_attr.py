"""Push-back, part 2: which neurons (MLP parts) or heads (attention parts) do it? (PUSHBACK.md, section 4)

  --stage attr   train cases: score every unit -> attr_<part>.pt
                 score = -(caption effect on the unit) x (gradient of L), integrated between the captioned and the
                 caption-free activation. It estimates how much L rises if this unit gets its caption-free value.
                 A positive score means that the unit's response to the caption lowers L: it pushes back.
  --stage swap   test cases: give the top k units their caption-free values and measure L -> swap_<part>.jsonl

Two rankings, both from train cases:
  conflict   mean score on absent cases minus mean score on present cases (main ranking)
  check      mean score on absent cases
"""
import argparse
import json

import torch

from pushback_lib import (SEED, SMOKE, CheckFailed, cases, engine, guarded, image, loop, out_dir, passed_parts, pos_types, prompt,
                          put_idx, slug, split_part)

N_TRAIN = 75                                 # absent cases of each kind (twice as many present cases)
N_TEST = 100                                 # test cases of each kind
STEPS = (0.125, 0.375, 0.625, 0.875)         # midpoints of four equal steps
KS = {"mlp": [1, 4, 16, 64, 256, 1024], "attn": [1, 2, 4, 8, 16]}
SHARE = 0.05                                 # the decision rule uses the top 5% of the units
N_RAND = 3


def z_sites(part):
    block, ls = split_part(part)
    return [f"z_{block}:{l}" for l in ls]


def by_unit(E, part, v, l):
    """Sum the last dimension over the entries of one unit: a neuron has one entry, a head has head_dim."""
    return v if part.startswith("mlp") else v.reshape(*v.shape[:-1], E.n_heads(l), E.head_dim(l)).sum(-1)


class checkpointed:
    """Recompute each layer in the backward pass, so that only one layer's attention weights are in memory."""

    def __init__(self, E, first):
        self.layers = list(E.layers)[first:]

    def __enter__(self):
        from torch.utils.checkpoint import checkpoint
        self.old = [l.forward for l in self.layers]
        for l, f in zip(self.layers, self.old):
            l.forward = lambda *a, f=f, **k: checkpoint(f, *a, use_reentrant=False, **k)

    def __exit__(self, *exc):
        for l in self.layers:
            del l.forward  # back to the method of the class


def attribution(E, c, part):
    """(site -> scores (n, units), sum of all scores, captioned and caption-free activations: site -> (n, d)) for one case."""
    sites = z_sites(part)
    img = image(c)
    _, own = E.run(prompt(c, "asserted"), img, capture=sites)
    _, twin = E.run(prompt(c, "none"), img, capture=sites)
    # tensors made in inference mode cannot take part in autograd: copy them outside it
    own, twin = ({s: v[0].clone() for s, v in d.items()} for d in (own, twin))
    grad = {s: torch.zeros_like(own[s]) for s in sites}
    first = split_part(part)[1][0]
    with checkpointed(E, first):
        for t in STEPS:
            leaf = {s: (own[s] + t * (twin[s] - own[s])).requires_grad_(True) for s in sites}
            _, got = E.run(prompt(c, "asserted"), img, rows=[{s: (lambda _, s=s: leaf[s]) for s in sites}], wrt=list(leaf.values()))
            for s, g in zip(leaf, got["grad"]):
                grad[s] += g.float() / len(STEPS)
    score = {s: by_unit(E, part, (twin[s] - own[s]) * grad[s], int(s.split(":")[1])) for s in sites}
    return score, float(sum(v.sum() for v in score.values())), own, twin


def direct(E, part, own, twin):
    """Site -> part of the score that a unit writes straight to the answer: its change at the answer slot, through the
    later layer scalars and the final norm (both fixed), onto the yes-minus-no direction."""
    R, block, out = E.R, split_part(part)[0], {}
    ny = len(R.yi)
    d = R.Wyn[:ny].mean(0) - R.Wyn[ny:].mean(0)
    for s in z_sites(part):
        l = int(s.split(":")[1])
        scale = 1.0
        for v in E.scalar[l:]:
            scale *= v
        w = E.write_scale(block, l, own[s])
        to_d = d * R.norm.weight.float() * (w if isinstance(w, float) else w[-1])
        dz = (twin[s] - own[s])[-1]
        out[s] = by_unit(E, part, scale * dz * (to_d @ E.out_proj(block, l).weight.float()), l)
    return out


def attr(part):
    E = engine()
    path = out_dir() / f"attr_{slug(part)}.pt"
    if path.exists():
        print(f"{path} exists, skipped")
        return
    sites = z_sites(part)
    cs = cases("train", N_TRAIN, per_present=2 * N_TRAIN)
    tot = {g: {q: {s: 0.0 for s in sites} for q in ("score", "direct", "act")} for g in ("absent", "present")}
    cnt, where, sums = {"absent": 0, "present": 0}, {"absent": {}, "present": {}}, []
    for k, c in enumerate(cs):
        score, total, own, twin = attribution(E, c, part)
        P = E.positions(c, "asserted")
        dla = direct(E, part, own, twin)
        G = tot[c["group"]]
        cnt[c["group"]] += 1
        for s in sites:
            l = int(s.split(":")[1])
            G["score"][s] = G["score"][s] + score[s].sum(0)
            G["direct"][s] = G["direct"][s] + dla[s]
            G["act"][s] = G["act"][s] + by_unit(E, part, own[s].abs(), l).mean(0)
            for i, t in enumerate(pos_types(P["n"], P["x"])):
                t = "x" if t == "x" else "answer slot" if t == "e1" else "before x" if t[0] == "a" else "after x"
                where[c["group"]][t] = where[c["group"]].get(t, 0.0) + float(score[s][i].sum())
        sums.append((c["group"], total))
        if k % 20 == 0:
            print(f"  {part} {k + 1}/{len(cs)}", flush=True)
    out = {g: {q: torch.stack([tot[g][q][s] / cnt[g] for s in sites]).cpu() for q in tot[g]} for g in tot}  # (layers, units)
    # RMS of the final norm is left out of "direct": it is one positive factor for all units
    torch.save(dict(**out, layers=split_part(part)[1], n=cnt, sum={g: sum(t for q, t in sums if q == g) / cnt[g] for g in cnt},
                    where={g: {t: v / cnt[g] for t, v in where[g].items()} for g in where}), path)


# ---------- swap ----------
def rankings(A):
    s = {"conflict": A["absent"]["score"] - A["present"]["score"], "check": A["absent"]["score"]}
    return {k: v.flatten().argsort(descending=True) for k, v in s.items()}


def matched(A, chosen, seed):
    """Random units that are not chosen: same layer, similar mean size of the activation (20 bins in each layer)."""
    act = (A["absent"]["act"] + A["present"]["act"]) / 2
    n_l, w = act.shape
    bins = (act.argsort(1).argsort(1) * min(20, w) // w + torch.arange(n_l)[:, None] * 1000).flatten()
    free = torch.ones(n_l * w, dtype=torch.bool)
    free[chosen] = False
    g = torch.Generator().manual_seed(SEED + seed)
    out = []
    for b in bins[chosen].unique():
        pool = ((bins == b) & free).nonzero().flatten()
        need = int((bins[chosen] == b).sum())
        if len(pool) < need:  # the bin is used up: take any free unit of the layer
            pool = ((torch.div(bins, 1000, rounding_mode="floor") == b // 1000) & free).nonzero().flatten()
        pick = pool[torch.randperm(len(pool), generator=g)[:need]]
        free[pick] = False
        out.append(pick)
    return torch.cat(out)


def unit_sets(E, part):
    """name -> {site: entries of its last dimension}"""
    p = out_dir() / f"attr_{slug(part)}.pt"
    if not p.exists():
        raise CheckFailed(f"{p} not found: run --stage attr first")
    A = torch.load(p, weights_only=True)
    n_l, w = A["absent"]["score"].shape
    block, ls = split_part(part)
    top = max(1, round(SHARE * n_l * w))
    rank = rankings(A)
    flat = {"all": torch.arange(n_l * w)}
    for name, order in rank.items():
        for k in KS[block]:
            if k < n_l * w:
                flat[f"{name}:{k}"] = order[:k]
        flat[f"{name}:top5%"] = order[:top]
    for i in range(N_RAND):
        flat[f"rand{i}:top5%"] = matched(A, rank["conflict"][:top], i)
    out = {}
    for name, ix in flat.items():
        out[name] = {}
        for j, l in enumerate(ls):
            u = ix[ix // w == j] % w
            if len(u):
                if block == "attn":
                    hd = E.head_dim(l)
                    u = (u[:, None] * hd + torch.arange(hd)).flatten()
                out[name][f"z_{block}:{l}"] = u.to(E.dev)
    return out, dict(n_units=n_l * w, top5=top)


def swap(part, bs):
    E = engine()
    sets, info = unit_sets(E, part)
    json.dump(info, open(out_dir() / f"swap_{slug(part)}_info.json", "w"))
    few = ["all", "conflict:top5%", "rand0:top5%"]

    def one(c):
        img = image(c)
        _, twin = E.run(prompt(c, "none"), img, capture=z_sites(part))
        res = {}
        for cap in ("asserted", "negated", "mention", "neutral"):
            cfg = {"base": {}}
            for name in (sets if cap == "asserted" else few):
                cfg[name] = {s: put_idx(twin[s][0], ix) for s, ix in sets[name].items()}
            res[cap] = E.scores(prompt(c, cap), img, cfg, bs)
        return dict(L=res)

    loop(out_dir() / f"swap_{slug(part)}.jsonl", cases("test", N_TEST), one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["attr", "swap"])
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    def go():
        ps = passed_parts()
        for p in ps:
            print(f"== {p}", flush=True)
            attr(p) if a.stage == "attr" else swap(p, a.batch_size)
        return f"{a.stage}: " + (", ".join(ps) or "no part passed the gate, nothing to do")
    guarded("NEURON_ATTR" + ("_SMOKE" if SMOKE else ""), go)


if __name__ == "__main__":
    main()
