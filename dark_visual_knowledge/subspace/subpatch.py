"""Subspace activation patching: is the caption's push carried by a low-rank caption subspace, and does it pass
through the presence code?

Copy of the logic of scripts/patch.py (suffix patching, caption-free run -> captioned run), but at one layer we
patch only a component of the difference:  t <- t + (c - t) B B^T   for an orthonormal basis B (d x k),
where c is the caption-free state and t the captioned state at the same suffix position (question + template tail,
aligned from the end; the image positions precede the caption and are identical in both runs).

Subspaces at each patched layer (fitted on TRAIN photos, phase 1):
  C_k     top-k eigenvectors of E[delta delta^T], delta = captioned - caption-free state, pooled over the suffix
          positions of train pairs (k = 1, 4, 16, 64)
  notC16  complement of C_16 (everything except the caption subspace)
  rand16  two random 16-dim subspaces (seeds 0, 1)
  pres    the paper's X-token presence probe direction at that layer, in raw residual space (w / sd), 1-dim
  full    the whole state (= scripts/patch.py 'suffix')
Pairs (held-out photos, phase 2): present (erased/orig), borrowed absent (constructed/orig), blurred absent
(erased/blur), each none -> "There is a X." (asserted).
rescue = (L_cap - L_patched) / (L_cap - L_none). Controls for the Makelov et al. (2024) illusion: the complement and
random subspaces of the same size, and the 1-dim probe direction (which should do little if the push bypasses it).

    python subspace/subpatch.py --layers 9,15,19,24
Output: runs/subspace/subpatch_<model>/{bases.pt, patch.jsonl}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

DVK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DVK / "src"))
sys.path.insert(0, str(DVK / "scripts"))
from dvk.common import Runner, config, data  # noqa: E402
from extract import caption_text, load_units, render  # noqa: E402

OLD = Path("/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs")
KS = [1, 4, 16, 64]


def pairs_of(units):
    by = {(u["item"], u["variant"], u["cond"]): u for u in units}
    out = []
    for u in units:
        kind = {("erased", "orig"): "P", ("constructed", "orig"): "A", ("erased", "blur"): "Bl"}.get((u["source"], u["variant"]))
        if kind is None or u["cond"] != "asserted" or (u["item"], u["variant"], "none") not in by:
            continue
        if kind == "A" and u.get("c1") in ("present", "ambiguous"):
            continue
        if kind != "A" and u.get("d1") == "yes":
            continue
        out.append((kind, by[(u["item"], u["variant"], "none")], u))
    out.sort(key=lambda p: (p[2]["lccn"], p[2]["item"], p[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="9,15,19,24")
    ap.add_argument("--max-train", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    slug = config.MODEL_SLUG
    out = DVK / "runs" / "subspace" / f"subpatch_{slug}"
    out.mkdir(parents=True, exist_ok=True)
    units = load_units(DVK / "data" / "units.jsonl", ["erased", "constructed"], 0, None)
    full_by_item = {}
    P = pairs_of(units)
    R = Runner()
    prompt = lambda u: data.prompt_text(caption_text(u, R.tok, full_by_item), u["question"])  # noqa: E731
    print(f"[{slug}] {R.n_layers} layers; pairs by split/kind:",
          {s: sum(1 for p in P if p[2]["split"] == s) for s in ("train", "val", "test")}, flush=True)

    # ---------------- phase 1: subspaces from train pairs
    bpath = out / "bases.pt"
    if bpath.exists():
        bases = torch.load(bpath)
    else:
        tr = [p for p in P if p[2]["split"] == "train"]
        g = torch.Generator().manual_seed(0)
        tr = [tr[i] for i in torch.randperm(len(tr), generator=g)[:args.max_train].tolist()]
        H = None
        M = {}
        n = {li: 0 for li in layers}
        t0 = time.time()
        for k, (kind, u0, u1) in enumerate(tr):
            img = render(u1)
            in0, pos0 = R.build([prompt(u0)], [img])
            c0, _ = R.capture_suffix_all_layers(in0, pos0)
            in1, pos1 = R.build([prompt(u1)], [img])
            c1, _ = R.capture_suffix_all_layers(in1, pos1)
            for li in layers:
                d = (c1[0, li] - c0[0, li]).double()          # (n_suf, H)
                if li not in M:
                    M[li] = torch.zeros(d.shape[1], d.shape[1], dtype=torch.float64, device=d.device)
                M[li] += d.T @ d
                n[li] += d.shape[0]
            if k % 100 == 0:
                print(f"  phase 1: {k + 1}/{len(tr)} {time.time() - t0:.0f}s", flush=True)
        probes = torch.load(OLD / slug / "main" / "readout" / "probes.pt", weights_only=False) if (OLD / slug).exists() else \
            torch.load(DVK / "runs" / slug / "main" / "readout" / "probes.pt", weights_only=False)
        bases = {}
        for li in layers:
            ev, V = torch.linalg.eigh(M[li] / n[li])
            V = V[:, torch.argsort(ev, descending=True)]
            ev = torch.sort(ev, descending=True).values
            d = V.shape[0]
            b = {f"C{k}": V[:, :k].float().cpu() for k in KS}
            b["notC16"] = V[:, 16:].float().cpu()
            for s in (0, 1):
                gg = torch.Generator().manual_seed(1000 + s)
                q, _ = torch.linalg.qr(torch.randn(d, 16, generator=gg, dtype=torch.float64))
                b[f"rand16_{s}"] = q.float()
            pr = probes[f"x:{li}"]
            w = (pr["w"] / pr["sd"]).double()
            b["pres"] = (w / w.norm())[:, None].float()
            b["_energy"] = (ev / ev.sum()).float().cpu()[:128]
            bases[li] = b
            print(f"  layer {li}: caption-delta energy in top 1/4/16/64 dirs: "
                  f"{[round(float(ev[:k].sum() / ev.sum()), 3) for k in KS]}", flush=True)
        torch.save(bases, bpath)

    # ---------------- phase 2: held-out pairs
    names = ["full", "C1", "C4", "C16", "C64", "notC16", "rand16_0", "rand16_1", "pres"]
    configs = [(li, nm) for li in layers for nm in names]
    dev = R.scorer.device if hasattr(R.scorer, "device") else "cuda"
    B = {li: {nm: (bases[li][nm].to(dev) if nm != "full" else None) for nm in names} for li in layers}
    held = [p for p in P if p[2]["split"] != "train"][args.shard::args.nshards]
    path = out / (f"patch.s{args.shard}of{args.nshards}.jsonl" if args.nshards > 1 else "patch.jsonl")
    done = {json.loads(l)["uid"] for l in open(path) if l.strip()} if path.exists() else set()
    held = [p for p in held if p[2]["uid"] not in done]
    print(f"phase 2: {len(held)} pairs, {len(configs)} configs -> {path}", flush=True)
    t0 = time.time()
    with open(path, "a") as f:
        for k, (kind, u0, u1) in enumerate(held):
            img = render(u1)
            p0, p1 = prompt(u0), prompt(u1)
            in0, pos0 = R.build([p0], [img])
            cache, L0 = R.capture_suffix_all_layers(in0, pos0)
            cache = cache[0]
            n_suf = cache.shape[1]
            in1, pos1 = R.build([p1], [img])
            _, L1 = R.capture_suffix_all_layers(in1, pos1)
            res = {}
            for b0 in range(0, len(configs), args.batch_size):
                cb = configs[b0:b0 + args.batch_size]
                inb, posb = R.build([p1] * len(cb), [img] * len(cb))
                Tb = inb["input_ids"].shape[1]

                def patch(li, t, cb=cb, Tb=Tb):
                    for r, (lj, nm) in enumerate(cb):
                        if lj != li:
                            continue
                        sl = slice(Tb - n_suf, Tb)
                        c = cache[li].float()
                        cur = t[r, sl, :].float()
                        if nm == "full":
                            new = c
                        else:
                            Q = B[li][nm]
                            new = cur + ((c - cur) @ Q) @ Q.T
                        t[r, sl, :] = new.to(t.dtype)

                o = R.forward_capture(inb, posb, [], layer_ids=[], patch=patch)
                for r, (lj, nm) in enumerate(cb):
                    res[f"{nm}:{lj}"] = round(o["L"][r].item(), 4)
            f.write(json.dumps(dict(uid=u1["uid"], item=u1["item"], kind=kind, lccn=u1["lccn"], split=u1["split"],
                                    L_none=round(L0[0].item(), 4), L_cap=round(L1[0].item(), 4), patched=res)) + "\n")
            f.flush()
            if k % 20 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(held)} {(k + 1) / el:.3f} pairs/s, eta {(len(held) - k - 1) / ((k + 1) / el) / 60:.0f} min", flush=True)
    print("SUBPATCH OK")


if __name__ == "__main__":
    main()
