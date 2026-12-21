"""R1 unit tests for internals/harness.py (brief 8.8), on six of the parity items.

    sbatch internals/slurm/gpu_py.sh internals/tests/test_harness.py

Tests 1 to 8 are the brief's. Tests 9 to 13 are extra checks of the harness itself, and 14 to 16 cover what
V1 added (k_relay, the grown sets, swapping text positions). One line per test and item, then a summary;
ends by asserting that every test passed. Writes nothing to disk.

Test 2 as the brief words it reads the weights that self_attn returns. Those are bf16: the model
computes the softmax in float32 and casts the result to bf16 before it uses or returns it. So:
  2a  blocked entries are exactly 0, in the returned weights and in the float32 weights;
  2b  rows sum to 1 within 1e-3 in the float32 weights, seen through a wrapper around
      torch.nn.functional.softmax;
  2c  the same sum on the returned bf16 weights is printed and is not part of the pass or fail.
      Rounding to bf16 alone can move a row sum by up to 2**-8 = 3.9e-3, with or without an edit.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import harness as H  # noqa: E402
from vlm_context import perturb  # noqa: E402

TEST_ITEMS = (0, 3, 5, 9, 10, 12)  # indices into internals/parity_items.txt: six photos, four grid shapes
LT, HT = 12, 5                     # layer and head of the one-head edit in test 4
ALPHA = 0.25                       # weight scale of test 12
PIX_MARGIN = 4                     # pixels by which resizing can spread the blur past a box edge (test 11)
RES, INFO = {}, {}


def record(test, item, ok, detail=""):
    RES.setdefault(test, []).append((item, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {test:58s} {item:16s} {detail}", flush=True)


def note(key, value):
    INFO.setdefault(key, []).append(value)


class SoftmaxProbe:
    """While active, passes every float32 (1, heads, S, S) softmax output to fn: the language model's
    attention weights before they are cast to bf16."""

    def __init__(self, n_heads, fn):
        self.n_heads, self.fn, self.calls = n_heads, fn, 0

    def __enter__(self):
        self.orig = F.softmax

        def wrapped(input, *a, **k):
            out = self.orig(input, *a, **k)
            if out.dim() == 4 and out.shape[1] == self.n_heads and out.shape[-1] == out.shape[-2] and out.dtype == torch.float32:
                self.calls += 1
                self.fn(out)
            return out

        F.softmax = wrapped
        return self

    def __exit__(self, *exc):
        F.softmax = self.orig


def layer0_weights(h, inputs, edits=()):
    """Layer 0's float32 attention weights, shape (heads, S, S), for one run."""
    got = []
    with SoftmaxProbe(h.n_heads, lambda out: got.append(out[0].clone()) if not got else None):
        h.run(inputs, edits=edits)
    return got[0]


def auroc(score, positive):
    """Probability that a positive has a higher score than a negative (average ranks for ties)."""
    ranks = pd.Series(score).rank().to_numpy()
    n1, n0 = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def blocked_and_rows(h, inputs, edits, pairs):
    """Run with `edits`; return the largest weight on the (sources, targets) pairs and the largest
    |row sum - 1|, for the float32 weights and for the returned (bf16) weights."""
    st = dict(ret_blocked=0.0, ret_row=0.0, f32_blocked=0.0, f32_row=0.0, layers=0)

    def on_returned(i, w):
        wf = w[0].float()
        st["ret_row"] = max(st["ret_row"], float((wf.sum(-1) - 1).abs().max()))
        for src, tgt in pairs:
            st["ret_blocked"] = max(st["ret_blocked"], float(wf[:, src[:, None], tgt[None, :]].abs().max()))
        st["layers"] += 1

    def on_f32(out):
        st["f32_row"] = max(st["f32_row"], float((out[0].sum(-1) - 1).abs().max()))
        for src, tgt in pairs:
            st["f32_blocked"] = max(st["f32_blocked"], float(out[0][:, src[:, None], tgt[None, :]].abs().max()))

    with SoftmaxProbe(h.n_heads, on_f32) as probe:
        res = h.run(inputs, edits=edits, on_weights=on_returned)
    st["softmax_calls"] = probe.calls
    return st, res


def synthetic_order(h, rows, cols):
    """Test 6: an image built at an already-resized size whose red channel is the token row and whose
    green channel is the token column. Patch p belongs to token p // merge**2, which must be cell
    (k // cols, k % cols)."""
    f = h.patch * h.merge
    yy, xx = np.mgrid[0:rows * f, 0:cols * f]
    arr = np.zeros((rows * f, cols * f, 3), np.uint8)
    arr[..., 0], arr[..., 1] = yy // f, xx // f
    ip = h.processor.image_processor
    out = ip(images=[Image.fromarray(arr)], return_tensors="pt")
    pv, grid = out["pixel_values"], [int(v) for v in out["image_grid_thw"][0].tolist()]
    n, per = pv.shape[0], pv.shape[1] // 3
    mean, std = np.array(ip.image_mean, dtype=float), np.array(ip.image_std, dtype=float)
    val = lambda ch: (pv[:, ch * per:(ch + 1) * per].double().numpy() * std[ch] + mean[ch]) * 255  # noqa: E731
    k = np.arange(n) // h.merge ** 2
    dev = max(np.abs(val(0) - (k // cols)[:, None]).max(), np.abs(val(1) - (k % cols)[:, None]).max())
    ok = grid == [1, rows * h.merge, cols * h.merge] and n == rows * cols * h.merge ** 2 and dev < 0.5
    return ok, f"grid={grid} patches={n} largest deviation from (k // cols, k % cols) = {dev:.4f}"


def show_positions(h, it, img):
    for cond in ("none", "nonvisual", "answer", "asserted"):
        inputs, pos = h.prepare(it, cond, img)
        ids = inputs["input_ids"][0]
        print(f"--- positions, {it['id']} {cond}: S={pos['S']} image={len(pos['image_pos'])} "
              f"({pos['rows']}x{pos['cols']}) post_image={len(pos['post_image_pos'])}")
        for g in ("caption_pos", "question_pos", "xq_pos", "xc_pos", "tail_pos", "last_pos"):
            print(f"    {g:13s} {len(pos[g]):3d}  {[h.tok.decode([int(ids[p])]) for p in pos[g].tolist()]}")


@torch.inference_mode()
def main():
    print(f"free space in home: {H.require_free_space():.1f} GB")
    items = H.load_items()
    by_id = {it["id"]: it for it in items}
    ids = (REPO / "internals" / "parity_items.txt").read_text().split()
    test_ids = [ids[i] for i in TEST_ITEMS]
    h = H.load()
    print(f"torch {torch.__version__} transformers {transformers.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"attention: language model {h.lm.config._attn_implementation}, vision tower {h.core.visual.config._attn_implementation}; "
          f"{h.n_layers} layers x {h.n_heads} heads", flush=True)
    other_img = H.open_image(by_id[ids[19]]["lccn"])
    assert by_id[ids[19]]["lccn"] not in {by_id[t]["lccn"] for t in test_ids}
    show_positions(h, by_id[test_ids[0]], H.open_image(by_id[test_ids[0]]["lccn"]))
    shapes = set()
    empty = torch.empty(0, dtype=torch.long)

    for tid in test_ids:
        it = by_id[tid]
        img = H.open_image(it["lccn"])
        inputs, pos = h.prepare(it, "none", img)
        sets = H.control_sets(it, pos["rows"], pos["cols"])
        tg = h.targets(pos, sets)
        S, src, E = pos["S"], pos["post_image_pos"], tg["evidence"]
        shapes.add((pos["rows"], pos["cols"]))
        clean = h.run(inputs)
        print(f"--- {tid} x={it['x']!r} grid={pos['rows']}x{pos['cols']} S={S} |E|={len(E)} box_area={sets['box_area']:.3f} "
              f"controls={[len(sets[c]['tokens']) if sets[c]['valid'] else None for c in ('ctrl1', 'ctrl2', 'ctrl3')]}", flush=True)

        # 10 (extra): the harness's clean pass is YesNoScorer.score on the same model
        dj = h.scorer.score([H.data.prompt_text("", it["question"])], [img])[0]
        record("10 clean pass equals YesNoScorer.score, same model", tid,
               abs(clean["ld"] - dj["logodds"]) < 2e-4 and clean["top_token"] == dj["top_token"] and clean["top_is_yesno"] == dj["top_is_yesno"],
               f"harness={clean['ld']:+.4f} scorer={dj['logodds']:+.4f}")

        # 1: the mask the hook receives; 3a: an edit with no targets changes nothing
        r = h.run(inputs, edits=[H.block(src, empty)])
        m = h.mask_seen
        tri = torch.tril(torch.ones(S, S, dtype=torch.bool, device=m.device))
        ok = (m.is_floating_point() and tuple(m.shape) == (1, 1, S, S) and bool(((m[0, 0] == 0) == tri).all())
              and bool((m[0, 0][~tri] == torch.finfo(m.dtype).min).all()))
        record("1 mask in the hook is float (1, 1, S, S), 0 or finfo.min", tid, ok, f"dtype={m.dtype} shape={tuple(m.shape)}")
        record("3a edit with an empty target set reproduces clean ld", tid, abs(r["ld"] - clean["ld"]) < 1e-4,
               f"diff={r['ld'] - clean['ld']:+.1e}")

        # 3b: value = log(1)
        r = h.run(inputs, edits=[H.scale(src, E, 1.0)])
        record("3b edit with value = log(1) reproduces clean ld", tid, abs(r["ld"] - clean["ld"]) < 1e-4,
               f"diff={r['ld'] - clean['ld']:+.1e}")

        # 2: K-full(evidence): blocked entries are exactly 0, rows sum to 1
        st, ko_e = blocked_and_rows(h, inputs, [H.k_full(pos, E)], [(src, E)])
        record("2a blocked entries are exactly 0 (returned and float32)", tid,
               st["ret_blocked"] == 0 and st["f32_blocked"] == 0 and st["layers"] == h.n_layers and st["softmax_calls"] == h.n_layers,
               f"largest blocked weight: returned={st['ret_blocked']:.1e} float32={st['f32_blocked']:.1e}; layers seen={st['layers']}")
        record("2b each row sums to 1 within 1e-3 (float32 weights)", tid, st["f32_row"] < 1e-3,
               f"largest |row sum - 1| = {st['f32_row']:.1e}")
        note("2c largest |row sum - 1| of the returned bf16 weights, K-full(evidence)", st["ret_row"])
        st0, _ = blocked_and_rows(h, inputs, [], [])
        note("2c largest |row sum - 1| of the returned bf16 weights, no edit", st0["ret_row"])

        # 2 again under a caption: K-cap together with K-full(evidence)
        inputs_a, pos_a = h.prepare(it, "answer", img)
        tg_a = h.targets(pos_a, sets)
        pairs = [(pos_a["post_caption_pos"], pos_a["caption_pos"]), (pos_a["post_image_pos"], tg_a["evidence"])]
        st, ko_a = blocked_and_rows(h, inputs_a, [H.k_cap(pos_a), H.k_full(pos_a, tg_a["evidence"])], pairs)
        record("2a/2b again under answer: K-cap with K-full(evidence)", tid,
               st["ret_blocked"] == 0 and st["f32_blocked"] == 0 and st["f32_row"] < 1e-3 and st["softmax_calls"] == h.n_layers,
               f"blocked={st['f32_blocked']:.1e} rows={st['f32_row']:.1e}")
        note("2c largest |row sum - 1| of the returned bf16 weights, K-cap with K-full(evidence)", st["ret_row"])

        # 4: an edit that names one head leaves the other heads' weights as in the clean run
        grab = {}
        h.run(inputs, on_weights=lambda i, w: grab.__setitem__("clean", w[0].clone()) if i == LT else None)
        h.run(inputs, edits=[H.block(src, E, layers=[LT], heads=[HT])],
              on_weights=lambda i, w: grab.__setitem__("edit", w[0].clone()) if i == LT else None)
        others = [k for k in range(h.n_heads) if k != HT]
        d_other = float((grab["edit"][others].float() - grab["clean"][others].float()).abs().max())
        now = float(grab["edit"][HT][src[:, None], E[None, :]].float().abs().max())
        before = float(grab["clean"][HT][src[:, None], E[None, :]].float().sum())
        record(f"4 one-head edit (layer {LT}, head {HT}) leaves other heads' weights", tid, d_other == 0 and now == 0 and before > 0,
               f"other heads: largest change={d_other:.1e}; head {HT} on the blocked edges: {before:.3f} before, {now:.1e} after")
        del grab

        # 5: under K-full(all) the picture does not matter
        grey = Image.new("RGB", img.size, (128, 128, 128))
        lds = []
        for im in (img, grey, other_img.resize(img.size)):
            inp, p = h.prepare(it, "none", im)
            assert (p["rows"], p["cols"], p["S"]) == (pos["rows"], pos["cols"], S)
            lds.append(h.run(inp, edits=[H.k_full(p, p["image_pos"])])["ld"])
        record("5 K-full(all): grey image or another photo changes ld < 1e-3", tid,
               max(abs(lds[1] - lds[0]), abs(lds[2] - lds[0])) < 1e-3,
               f"photo={lds[0]:+.4f} grey={lds[1] - lds[0]:+.1e} other photo={lds[2] - lds[0]:+.1e}")

        # 6a: number of image tokens
        record("6a number of image tokens equals rows * cols", tid, pos["n_image_tokens"] == pos["rows"] * pos["cols"],
               f"{pos['n_image_tokens']} = {pos['rows']} x {pos['cols']}")

        # 7 and 8: patching
        erased = perturb.blur_boxes(img, it["boxes"])
        inputs_e, pos_e = h.prepare(it, "none", erased)
        assert (pos_e["rows"], pos_e["cols"], pos_e["S"]) == (pos["rows"], pos["cols"], S), "the blurred image has another token grid"
        assert torch.equal(pos_e["image_pos"], pos["image_pos"])
        own = h.run(inputs, capture=pos["image_pos"])
        r7 = h.run(inputs, patches=dict(positions=pos["image_pos"], cache=own["cache"]))
        record("7 patching a run with its own cache reproduces clean ld", tid,
               abs(r7["ld"] - clean["ld"]) < 1e-3 and abs(own["ld"] - clean["ld"]) < 1e-4, f"diff={r7['ld'] - clean['ld']:+.1e}")
        donor = h.run(inputs_e, capture=pos_e["image_pos"])
        r8 = h.run(inputs, patches=dict(positions=pos["image_pos"], cache=donor["cache"]))
        record("8 patching every image position from the blurred run", tid, abs(r8["ld"] - donor["ld"]) < 0.05,
               f"patched={r8['ld']:+.4f} blurred run={donor['ld']:+.4f} diff={r8['ld'] - donor['ld']:+.1e} (clean {clean['ld']:+.4f})")
        del own, donor

        # 9 (extra): reusing the vision tower's output
        vo = h.encode(inputs)
        r9a = h.run(inputs, vision=vo)
        r9b = h.run(inputs, edits=[H.k_full(pos, E)], vision=vo)
        record("9 reusing the vision tower's output changes nothing", tid,
               abs(r9a["ld"] - clean["ld"]) < 1e-4 and abs(r9b["ld"] - ko_e["ld"]) < 1e-4,
               f"clean diff={r9a['ld'] - clean['ld']:+.1e} K-full(evidence) diff={r9b['ld'] - ko_e['ld']:+.1e}")

        # 11 (extra): on the real photo, the blurred pixels sit in the cells that the box-to-token map names.
        # blur_boxes changes no pixel outside the boxes, so no token whose cell is clear of every box
        # (grown by a few pixels for the resize) may differ, and nearly every token of E must differ.
        n_tok = pos["n_image_tokens"]
        dpix = (inputs["pixel_values"].float() - inputs_e["pixel_values"].float()).abs().amax(1)
        changed = (dpix.reshape(n_tok, h.merge ** 2).amax(1) > 0).cpu().numpy()
        cell_px = h.patch * h.merge
        mx, my = PIX_MARGIN / (pos["cols"] * cell_px), PIX_MARGIN / (pos["rows"] * cell_px)
        grown = [[b[0] - mx, b[1] - my, b[2] + mx, b[3] + my] for b in it["boxes"]]
        near = H.cell_shares(grown, pos["rows"], pos["cols"]).reshape(-1) > 0
        in_e = np.zeros(n_tok, bool)
        in_e[sets["evidence"]] = True
        stray, share_e = int((changed & ~near).sum()), float(changed[in_e].mean())
        record("11 blurred pixels: none outside the boxes, >= 90% of E changed", tid, stray == 0 and share_e >= 0.9,
               f"tokens with changed pixels={int(changed.sum())}, of them outside the boxes={stray}; share of E changed={share_e:.3f}")
        # for the log, not a test: how far the blur moves the vision tower's output inside and outside E
        ve = h.encode(inputs_e)
        d = (torch.cat(list(vo.pooler_output), 0).float() - torch.cat(list(ve.pooler_output), 0).float()).norm(dim=-1).cpu().numpy()
        a = auroc(d, in_e)
        note("11b AUROC of the vision output's change for membership in E", a)
        note("11b mean change of the vision output outside E / inside E", float(d[~in_e].mean() / d[in_e].mean()))
        print(f"      vision output change under the blur: AUROC for E={a:.3f} mean inside={d[in_e].mean():.2f} outside={d[~in_e].mean():.2f} "
              f"(|E|={int(in_e.sum())} of {n_tok})")
        del vo, ve

        # 12 (extra): value = log(alpha) scales the weight by alpha before the row is renormalized.
        # Checked in layer 0, the one layer whose input is the same in both runs.
        w_clean = layer0_weights(h, inputs)
        w_edit = layer0_weights(h, inputs, [H.scale(src, E, ALPHA, layers=[0])])
        wc, got = w_clean[:, src, :].double(), w_edit[:, src, :].double()
        mass = wc[:, :, E].sum(-1, keepdim=True)
        expect = wc.clone()
        expect[:, :, E] *= ALPHA
        expect = expect / (1 - (1 - ALPHA) * mass)
        err = float((got - expect).abs().max())
        other = float((w_edit[:, :int(src[0]), :] - w_clean[:, :int(src[0]), :]).abs().max())
        record(f"12 value = log({ALPHA}) scales the weight, then renormalizes (layer 0)", tid, err < 1e-5 and other == 0 and float(mass.max()) > 0,
               f"largest error against alpha * w / (1 - (1 - alpha) * mass)={err:.1e}; rows of other sources changed by {other:.1e}; "
               f"largest clean mass on E={float(mass.max()):.3f}")
        del w_clean, w_edit, wc, got, expect

        # 13 (extra): every named intervention runs on every target set and gives a finite score.
        # The scores are not printed: they are R2's to measure, after the predictions are committed.
        ran, ok = [], True
        for name, T in tg.items():
            if T is not None:
                ok &= math.isfinite(h.run(inputs, edits=[H.k_full(pos, T)])["ld"])
                ok &= math.isfinite(h.run(inputs, edits=[H.k_direct(pos, T)])["ld"])
                ran.append(name)
        ok &= math.isfinite(h.run(inputs_a, edits=[H.k_cap(pos_a)])["ld"]) and math.isfinite(ko_a["ld"])
        record("13 K-full, K-direct and K-cap run on every target set", tid, ok, f"target sets: {ran}")

        # 14 (V1): the relay block and the direct block split the full block: no source in both, together the same scores
        split_ok, gaps = True, []
        for inp, p, t in ((inputs, pos, tg), (inputs_a, pos_a, tg_a)):
            a, b, full = (set(H.k_relay(p, t["evidence"])["sources"].tolist()), set(H.k_direct(p, t["evidence"])["sources"].tolist()),
                          set(H.k_full(p, t["evidence"])["sources"].tolist()))
            split_ok &= not (a & b) and (a | b) == full and a == {p["vision_end"]} | set(p["caption_pos"].tolist())
            both = h.run(inp, edits=[H.k_relay(p, t["evidence"]), H.k_direct(p, t["evidence"])])["ld"]
            gaps.append(abs(both - h.run(inp, edits=[H.k_full(p, t["evidence"])])["ld"]))
        record("14 K-relay and K-direct together equal K-full, no shared source", tid, split_ok and max(gaps) == 0, f"gaps, none and answer: {gaps}")

        # 15 (V1): the grown sets, against a dilation computed another way
        ring = H.ring_sets(sets, pos["rows"], pos["cols"])

        def dilate(toks):
            m = np.zeros((pos["rows"] + 2, pos["cols"] + 2), bool)
            for k in toks:
                m[1 + k // pos["cols"], 1 + k % pos["cols"]] = True
            g = np.any([np.roll(m, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
            return set(np.flatnonzero(g[1:-1, 1:-1].reshape(-1)).tolist())
        e1 = dilate(sets["evidence"])
        c1 = dilate(sets["ctrl1"]["tokens"]) - e1 if sets["ctrl1"]["valid"] else None
        ok = set(ring["evidence_b1"]) == e1 and (ring["ctrl1_b1"] is None if c1 is None else set(ring["ctrl1_b1"]) == c1)
        tg_r = h.targets(pos, {**sets, **ring})
        ok &= len(tg_r["evidence_b1"]) == len(e1) and (tg_r["ctrl1_b1"] is None) == (c1 is None)
        record("15 sets grown by one cell equal a dilation; control clear of E", tid, ok,
               f"|E|={len(sets['evidence'])} -> {len(e1)}, control 1: {None if c1 is None else (len(sets['ctrl1']['tokens']), len(c1))}")

        # 16 (V1): text positions before the image cannot depend on it, so swapping them changes nothing;
        # swapping every position from the blurred run gives the blurred run's score
        inputs_b, pos_b = h.prepare(it, "answer", erased)
        every = torch.arange(pos_a["S"], device=inputs_a["input_ids"].device)
        pre = every[:int(pos_a["image_pos"][0])]
        o, b = h.run(inputs_a, capture=every), h.run(inputs_b, capture=every)
        s_pre = h.run(inputs_a, patches=dict(positions=pre, cache=b["cache"]))["ld"]
        s_all = h.run(inputs_a, patches=dict(positions=every, cache=b["cache"]))["ld"]
        record("16 swap before the image: own score; swap everywhere: donor's", tid, abs(s_pre - o["ld"]) < 1e-3 and abs(s_all - b["ld"]) < 1e-3,
               f"before the image: {s_pre - o['ld']:+.1e}; every position: {s_all - b['ld']:+.1e}")
        del o, b

    # 6b: patch order, once per grid shape
    for rows, cols in sorted(shapes):
        ok, detail = synthetic_order(h, rows, cols)
        record("6b synthetic image: pixel_values order is k -> (k // cols, k % cols)", f"{rows}x{cols}", ok, detail)

    print("\n=== summary ===")
    failed = []
    for test in sorted(RES, key=lambda t: (int(re.match(r"\d+", t).group()), t)):
        rows_ = RES[test]
        n_ok = sum(ok for _, ok, _ in rows_)
        print(f"{'PASS' if n_ok == len(rows_) else 'FAIL'}  {test:58s} {n_ok} of {len(rows_)}")
        if n_ok != len(rows_):
            failed.append(test)
    for key, vals in INFO.items():
        print(f"note  {key}: min {min(vals):.3g}, max {max(vals):.3g} over {len(vals)} items" + (f" (2**-8 = {2 ** -8:.3g})" if key.startswith("2c") else ""))
    print(f"free space in home: {H.free_gb():.1f} GB")
    assert not failed, f"unit tests failed: {failed}"
    print("ALL UNIT TESTS PASS")


if __name__ == "__main__":
    main()
