"""V1 Stage 4: diagnostics on S400, the 400 COCO images fixed before any scoring (section 9 of V1_BRIEF.md).

Parts, each on its own captions:
  a  how many visible tokens are enough: block every image token except V_k, k of the cells that no box of X
     touches, k in 1, 4, 16, 64, two draws. The draws are nested (V_1 in V_4 in V_16 in V_64) and the same for every caption.
  b  ways of removing the object: the layer inputs at some image positions are overwritten, in every layer,
     with those of a donor run on the image with X's boxes blurred (or control 1's boxes blurred).
     ld_patch_ev: E. ld_patch_comp: every image position outside E. ld_patch_all: all of them; must equal ld_blur.
     ld_patch_ctrl: control 1's tokens, from the control-blurred donor.
     The donors are captured under the same caption as the run they are used in. Their image states should not
     depend on it (the image comes first); donor_gap() measures that on five items.
  c  what the text positions carry: the same for a set of text positions, between the original and the blurred
     image. ld_swapN_<set>: original run, set overwritten from the blurred run. ld_swapD_<set>: the reverse.
     Sets: relay (vision-end token and caption), question, xq (X's phrase in the question), pre (before the image).
  d  attention share: head-mean attention, per layer, from the last position and from the question positions (mean)
     to every image token, E, the caption and the question. Its own table, one row per layer, source and target.

    sbatch internals/slurm/gpu_py.sh -I -B -u internals/scripts/v1_diag.py --check 20
    sbatch internals/slurm/gpu_py.sh -I -B -u internals/scripts/v1_diag.py --shard 0 --nshards 2
    sbatch internals/slurm/cpu_py.sh -I -B -u internals/scripts/v1_diag.py --merge
    the 8B model: --parts a

Nothing but the two tables is written: cached layer inputs stay on the GPU and are dropped after each image.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import base as B  # noqa: E402
import v1_data as V  # noqa: E402
from vlm_context import config, perturb  # noqa: E402

KS, SEEDS = (1, 4, 16, 64), (0, 1)
CONDS = {"a": ["none", "asserted", "negated", "other_image"], "b": ["none", "asserted", "human_names"],
         "c": ["none", "asserted", "mention", "human_names"], "d": ["none", "asserted", "negated", "mention", "human_names", "human_silent"]}
SETS = ("relay", "question", "xq", "pre")
SOURCES, TARGETS = ("last", "question"), ("image", "evidence", "caption", "question")
VK = [f"ld_vk{k}_s{s}" for k in KS for s in SEEDS]
PATCH = ["ld_patch_ev", "ld_patch_ctrl", "ld_patch_comp", "ld_patch_all"]
SWAP = [f"ld_swap{d}_{s}" for d in "ND" for s in SETS]
COLS = ["item", "item_key", "lccn", "kind", "cond", "n_image_tokens", "n_evidence_tokens", "n_outside_tokens", "ld_clean", "ld_ko_all", "ld_blur"] + VK + PATCH + SWAP
N = dict(passes=0)


def visible_sets(it, rows, cols):
    """V_k per seed: the first k of one random order of the cells that no box of X touches."""
    share = B.cell_shares(it["boxes"], rows, cols).reshape(-1)
    outside = [int(k) for k in np.flatnonzero(share <= 1e-12)]
    out = {}
    for s in SEEDS:
        order = random.Random(f"{s}:{it['id']}:visible").sample(outside, min(max(KS), len(outside)))
        for k in KS:
            out[k, s] = order[:k] if len(outside) >= k else None
    return out, len(outside)


class Worst:
    """The largest gap seen per check. A gap over its limit stops the run."""

    def __init__(self):
        self.d = {}

    def see(self, name, gap, limit):
        n, w, _ = self.d.get(name, (0, 0.0, limit))
        self.d[name] = (n + 1, max(w, abs(gap)), limit)
        assert abs(gap) <= limit, f"CHECK FAILED: {name}: {gap} (limit {limit})"

    def report(self):
        print("\n| Check | Comparisons | Largest gap | Limit |\n|---|---|---|---|")
        for k, (n, w, lim) in sorted(self.d.items()):
            print(f"| {k} | {n} | {w:.2e} | {lim:g} |")


def donor_gap(h, ds, units):
    """Do a donor's states at the image positions depend on the caption? They come before it, so they should not.
    Prints, per item, the largest difference between a capture under `none` and one under `asserted`, the largest
    state, and the share of the entries that differ."""
    print("\n| Item | Largest difference, `none` against `asserted` | Largest state | Entries that differ |\n|---|---|---|---|")
    for it, _ in units:
        blurred = perturb.blur_boxes(ds.open_image(it), it["boxes"])
        acts = []
        for cond in ("none", "asserted"):
            inputs, pos = h.prepare(it, cond, blurred)
            N["passes"] += 1
            acts.append(h.run(inputs, capture=pos["image_pos"])["cache"]["acts"])
        d = [(x.float() - y.float()).abs() for x, y in zip(*acts)]
        n = sum(x.numel() for x in d)
        print(f"| {it['id']} | {max(float(x.max()) for x in d):.2e} | {max(float(x.abs().max()) for x in acts[0]):.0f} | {100 * sum(int((x > 0).sum()) for x in d) / n:.2f}% |", flush=True)


def run_unit(h, H, torch, ds, it, parts, worst):
    img = ds.open_image(it)
    inputs0, pos0 = h.prepare(it, "none", img)
    rows_, cols_ = pos0["rows"], pos0["cols"]
    sets = H.control_sets(it, rows_, cols_)
    blurred = perturb.blur_boxes(img, it["boxes"])

    def encode(im):
        inp = h.prepare(it, "none", im)[0]
        assert inp["image_grid_thw"].equal(inputs0["image_grid_thw"]) and inp["input_ids"].equal(inputs0["input_ids"]), "another token grid"
        return h.encode(inp)

    vis = {"orig": h.encode(inputs0), "blur": encode(blurred)}
    if "b" in parts and sets["ctrl1"]["valid"]:
        vis["cblur"] = encode(perturb.blur_boxes(img, sets["ctrl1"]["boxes"]))

    def run(inputs, image, *edits, **kw):
        N["passes"] += 1
        return h.run(inputs, edits=list(edits), vision=vis[image], **kw)

    vk, n_out = visible_sets(it, rows_, cols_)
    out, att = [], []
    have = ds.conds(it)
    for cond in [c for c in have if any(c in CONDS[p] for p in parts)]:
        inputs, pos = h.prepare(it, cond, img)
        tg = h.targets(pos, sets)
        ip = pos["image_pos"]
        r = dict(item=it["id"], item_key=V.item_key(it), lccn=it["lccn"], kind=it["kind"], cond=cond, n_image_tokens=pos["n_image_tokens"],
                 n_evidence_tokens=sets["n_evidence_tokens"], n_outside_tokens=n_out)
        grab = {}
        if "d" in parts and cond in CONDS["d"]:
            tsets = {"image": ip, "evidence": tg["evidence"], "caption": pos["caption_pos"], "question": pos["question_pos"]}

            def on_weights(layer, w, tsets=tsets, pos=pos, grab=grab):
                m = w[0].float().mean(0)                                   # head mean, (S, S)
                src = torch.stack([m[pos["last_pos"][0]], m[pos["question_pos"]].mean(0)])
                grab[layer] = torch.stack([src[:, t].sum(1) if t.numel() else src.new_zeros(2) for t in tsets.values()], 1)
            r["ld_clean"] = run(inputs, "orig", on_weights=on_weights)["ld"]
            a = torch.stack([grab[i] for i in range(h.n_layers)]).cpu().numpy()   # (layers, sources, targets)
            att.append((it["id"], cond, a))
        else:
            r["ld_clean"] = run(inputs, "orig")["ld"]

        if "a" in parts and cond in CONDS["a"]:
            r["ld_ko_all"] = run(inputs, "orig", H.k_full(pos, ip))["ld"]
            for (k, s), keep in vk.items():
                if keep is None:
                    continue
                mask = torch.ones(len(ip), dtype=torch.bool, device=ip.device)
                mask[torch.tensor(keep, device=ip.device)] = False
                r[f"ld_vk{k}_s{s}"] = run(inputs, "orig", H.k_full(pos, ip[mask]))["ld"]

        if "b" in parts and cond in CONDS["b"]:
            r["ld_blur"] = run(inputs, "blur")["ld"]
            donors = {d: run(inputs, d, capture=ip)["cache"] for d in ("blur", "cblur") if d in vis}
            patch = lambda p, d: run(inputs, "orig", patches=dict(positions=p, cache=donors[d]))["ld"]  # noqa: E731
            r["ld_patch_ev"], r["ld_patch_comp"], r["ld_patch_all"] = patch(tg["evidence"], "blur"), patch(tg["allbut"], "blur"), patch(ip, "blur")
            worst.see("ld_patch_all against ld_blur", r["ld_patch_all"] - r["ld_blur"], 1e-3)
            if "cblur" in donors:
                r["ld_patch_ctrl"] = patch(tg["ctrl1"], "cblur")

        if "c" in parts and cond in CONDS["c"]:
            pre = torch.arange(0, int(ip[0]), device=ip.device)
            text = torch.cat([pre, pos["post_image_pos"]])
            late = set(pos["post_caption_pos"].tolist())
            relay = torch.tensor([p for p in pos["post_image_pos"].tolist() if p not in late], device=ip.device)
            assert relay.tolist() == [pos["vision_end"]] + pos["caption_pos"].tolist()
            o, b = run(inputs, "orig", capture=text), run(inputs, "blur", capture=text)
            r["ld_blur"] = b["ld"]
            for name, p in (("relay", relay), ("question", pos["question_pos"]), ("xq", pos["xq_pos"]), ("pre", pre)):
                r[f"ld_swapN_{name}"] = run(inputs, "orig", patches=dict(positions=p, cache=b["cache"]))["ld"]
                r[f"ld_swapD_{name}"] = run(inputs, "blur", patches=dict(positions=p, cache=o["cache"]))["ld"]
            worst.see("positions before the image swapped, against the recipient's own score",
                      max(abs(r["ld_swapN_pre"] - o["ld"]), abs(r["ld_swapD_pre"] - b["ld"])), 1e-3)
        out.append(r)
    return out, att


def att_frame(att):
    parts = []
    for item, cond, a in att:
        L, S, T = a.shape
        parts.append(pd.DataFrame(dict(item=item, cond=cond, layer=np.repeat(np.arange(L), S * T).astype("int16"),
                                       source=np.tile(np.repeat(SOURCES, T), L), target=np.tile(TARGETS, L * S), share=a.reshape(-1).astype("float32"))))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["item", "cond", "layer", "source", "target", "share"])


def write(df, path):
    B.require_free_space()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def read(kind, name):
    files = sorted(V.PARTS.glob(f"{kind}_{name}.*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def merge(ds, name, parts):
    units = V.s400(ds)
    d = V.one_copy(read("coco_diag", name), ["item", "cond"], [c for c in COLS if c.startswith("ld_")])
    conds = {c for p in parts for c in CONDS[p]}
    want = [(u[0]["id"], c) for u in units for c in ds.conds(u[0]) if c in conds]
    assert not d.duplicated(["item", "cond"]).any() and set(zip(d.item, d.cond)) == set(want), (len(d), len(want))
    ds.check_keys(d, name)
    d = d.set_index(["item", "cond"]).loc[want].reset_index()
    d = d[[c for c in COLS if d[c].notna().any()]]
    if "a" in parts:
        g = d[d.cond.isin(CONDS["a"])]
        for k in KS:
            assert (g[[f"ld_vk{k}_s{s}" for s in SEEDS]].notna().all(axis=1) == (g.n_outside_tokens >= k)).all()
        print(f"part a: items with too few cells outside the boxes for k = 64: {g[g.n_outside_tokens < 64].item.nunique()}")
    if "b" in parts:
        assert not d[d.cond.isin(CONDS["b"])][["ld_blur", "ld_patch_ev", "ld_patch_comp", "ld_patch_all"]].isna().any().any()
    if "c" in parts:
        assert not d[d.cond.isin(CONDS["c"])][SWAP].isna().any().any()
    core = V.V1 / f"coco_core_{name}.parquet"
    if core.exists():      # the same passes as Stage 3 give the same scores
        c = pd.read_parquet(core).set_index(["item", "cond"])
        e = d.set_index(["item", "cond"])
        for col in ("ld_clean", "ld_ko_all", "ld_blur"):
            if col in e:
                v = e[col].dropna()
                gap = float((v - c.loc[v.index, col]).abs().max())
                print(f"{col} against the core table: {len(v)} rows, largest gap {gap:.2e}")
                assert gap < 1e-3, col
    out = V.V1 / f"coco_diag_{name}.parquet"
    write(d, out)
    print(f"wrote {out}: {len(d)} rows, {d.item.nunique()} items, {out.stat().st_size / 1e6:.2f} MB")
    if "d" in parts:
        a = V.one_copy(read("coco_attn", name), ["item", "cond", "layer", "source", "target"], ["share"])
        w = [(u[0]["id"], c) for u in units for c in ds.conds(u[0]) if c in CONDS["d"]]
        assert set(zip(a.item, a.cond)) == set(w) and not a.duplicated(["item", "cond", "layer", "source", "target"]).any()
        n_layers = a.layer.nunique()
        assert len(a) == len(w) * n_layers * len(SOURCES) * len(TARGETS) and a.share.between(0, 1.01).all()
        for c in ("item", "cond", "source", "target"):
            a[c] = a[c].astype("category")
        out = V.V1 / f"coco_attn_{name}.parquet"
        write(a, out)
        print(f"wrote {out}: {len(a)} rows, {n_layers} layers, {out.stat().st_size / 1e6:.2f} MB")
    print("DIAG MERGE OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abcd")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--check", type=int, default=0, help="run the first N images of S400 and print the checks; their rows are kept")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    ds, name = V.load("coco"), V.slug()
    if args.merge:
        return merge(ds, name, args.parts)
    units = V.s400(ds)
    tag = "check" if args.check else f"shard{args.shard}of{args.nshards}"
    units = units[:args.check] if args.check else units[args.shard::args.nshards]
    p_diag, p_attn = V.PARTS / f"coco_diag_{name}.{tag}.parquet", V.PARTS / f"coco_attn_{name}.{tag}.parquet"
    old = read("coco_diag", name)
    if old is not None:
        ds.check_keys(old, name)
    done = set() if old is None or args.check else set(old.item)      # items are written whole
    mine = pd.read_parquet(p_diag) if p_diag.exists() and not args.check else None
    mine_a = pd.read_parquet(p_attn) if p_attn.exists() and mine is not None else None
    if mine_a is not None:      # a job stopped between the two writes left attention rows of items that will run again
        mine_a = mine_a[mine_a.item.isin(set(mine.item))]
    todo = [u for u in units if u[0]["id"] not in done]
    print(f"free in home: {B.require_free_space():.1f} GB; {len(units)} images in this job, {len(todo)} to run; parts {args.parts}", flush=True)
    if not todo:
        return print("V1 DIAG OK (nothing to do)")

    ds.read_ahead(todo)
    import torch
    import transformers
    import harness as H
    h = H.load()
    print(f"torch {torch.__version__} transformers {transformers.__version__} gpu={torch.cuda.get_device_name(0)} model={config.MODEL_ID}", flush=True)
    if args.check and "b" in args.parts:
        donor_gap(h, ds, V.s400(ds)[:5])
    rows, att, worst, t0 = [], [], Worst(), time.time()

    def store():
        new = pd.DataFrame(rows, columns=COLS)
        if "d" in args.parts:      # the attention rows first: an item counts as done once it is in the diag file
            na = att_frame(att)
            write(na if mine_a is None else pd.concat([mine_a, na], ignore_index=True), p_attn)
        write(new if mine is None else pd.concat([mine, new], ignore_index=True), p_diag)

    with torch.inference_mode():
        for k, (it, _) in enumerate(todo):
            r, a = run_unit(h, H, torch, ds, it, args.parts, worst)
            rows += r
            att += a
            if (k + 1) % args.every == 0 or k + 1 == len(todo):
                store()
            if k % 25 == 0 or k + 1 == len(todo):
                dt = time.time() - t0
                print(f"  {k + 1} of {len(todo)} images, {N['passes']} passes, {dt:.0f}s, {N['passes'] / dt:.1f} passes per second, "
                      f"about {dt / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
    print(f"ran {N['passes']} passes in {time.time() - t0:.0f}s; peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    worst.report()
    print("V1 DIAG OK")


if __name__ == "__main__":
    main()
