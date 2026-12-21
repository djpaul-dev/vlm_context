"""R0 step 6, Parity A: environment parity with DJ's published scores, before any hook exists.

DJ's unmodified YesNoScorer.score, one prompt per call, on the 20 items of internals/parity_items.txt
under none, nonvisual and answer, on the original and the blurred image. Each score is compared with
the row of the same key in DJ's erase.jsonl.

Output    internals/report/parity_env.csv with key, ld_mine, ld_dj, diff   (diff = mine - DJ's)
Done when 120 rows, median |diff| <= 0.15, largest |diff| <= 0.5

--batched adds a diagnostic that is not part of the Done-when check: the same keys scored in DJ's own
batches (batch size 8, left padding, his job order, read from the row order of erase.jsonl and built
with his make_jobs and render_image). That takes batch composition out of the comparison, so what is
left is the environment. Output: internals/report/parity_env_batched.csv.

Also writes internals/config_snapshot.json (brief 8.1) and prints one rendered prompt with its input_ids.
Resumable: raw rows go to $VLMCTX_SCRATCH/internals/results/parity_env*.jsonl and are skipped when present.
"""
import argparse
import csv
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from PIL import Image  # noqa: E402

from vlm_context import config, data, extra, perturb  # noqa: E402
from vlm_context.model import YesNoScorer  # noqa: E402

CONDS, VARIANTS = ["none", "nonvisual", "answer"], ["orig", "erased"]
RES = config.SCRATCH / "internals" / "results"
REP = REPO / "internals" / "report"
MED_MAX, ABS_MAX = 0.15, 0.5


def read_jsonl(p):
    if not Path(p).exists():
        return []
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # half line from a requeued job
    return out


def stats(diffs):
    a = sorted(abs(d) for d in diffs)
    return dict(n=len(a), median=statistics.median(a), mean=sum(a) / len(a), p90=a[int(0.9 * (len(a) - 1))], max=a[-1])


def plain(x):
    """A size object as a plain dict, whatever class this transformers version uses for it."""
    if x is None or isinstance(x, (int, float, str, list, tuple)):
        return x
    for conv in (dict, vars):
        try:
            return {k: v for k, v in conv(x).items() if v is not None}
        except Exception:
            pass
    return str(x)


def snapshot(scorer, extra_info):
    """Model and processor facts the brief asks for in 8.1 and section 12."""
    core = scorer.model.model
    lm = core.language_model
    ip = scorer.processor.image_processor
    g = lambda o, k: getattr(o, k, None)
    try:
        from huggingface_hub import snapshot_download
        model_snapshot = Path(snapshot_download(config.MODEL_ID, local_files_only=True)).name
    except Exception as e:
        model_snapshot = f"unknown ({type(e).__name__})"
    import PIL
    import tokenizers
    import torchvision
    vc = g(core.config, "vision_config")
    snap = dict(
        model_id=config.MODEL_ID, model_snapshot=model_snapshot,
        versions=dict(python=platform.python_version(), torch=torch.__version__, cuda_build=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version(), transformers=transformers.__version__,
                      tokenizers=tokenizers.__version__, torchvision=torchvision.__version__,
                      pillow=PIL.__version__, numpy=np.__version__),
        gpu=torch.cuda.get_device_name(0),
        classes=dict(model=type(scorer.model).__name__, core=type(core).__name__, language_model=type(lm).__name__,
                     decoder_layer=type(lm.layers[0]).__name__, self_attn=type(lm.layers[0].self_attn).__name__,
                     visual=type(g(core, "visual")).__name__, processor=type(scorer.processor).__name__,
                     image_processor=type(ip).__name__, tokenizer=type(scorer.processor.tokenizer).__name__),
        language_model=dict(num_hidden_layers=lm.config.num_hidden_layers, num_attention_heads=lm.config.num_attention_heads,
                            num_key_value_heads=g(lm.config, "num_key_value_heads"), hidden_size=lm.config.hidden_size,
                            head_dim=g(lm.layers[0].self_attn, "head_dim"), n_layers_in_module=len(lm.layers),
                            vocab_size=lm.config.vocab_size, attn_implementation=g(lm.config, "_attn_implementation"),
                            dtype=str(next(lm.parameters()).dtype)),
        has_set_attn_implementation=hasattr(scorer.model, "set_attn_implementation"),
        token_ids=dict(image_token_id=g(core.config, "image_token_id"), vision_start_token_id=g(core.config, "vision_start_token_id"),
                       vision_end_token_id=g(core.config, "vision_end_token_id"), yes=scorer.yes_ids, no=scorer.no_ids),
        softcap=scorer.softcap,
        image_processor=dict(size=plain(g(ip, "size")), patch_size=g(ip, "patch_size"),
                             merge_size=g(ip, "merge_size"), temporal_patch_size=g(ip, "temporal_patch_size"),
                             min_pixels=g(ip, "min_pixels"), max_pixels=g(ip, "max_pixels"), do_resize=g(ip, "do_resize"),
                             resample=str(g(ip, "resample")), do_rescale=g(ip, "do_rescale"), do_normalize=g(ip, "do_normalize"),
                             image_mean=g(ip, "image_mean"), image_std=g(ip, "image_std")),
        vision_config=None if vc is None else dict(depth=g(vc, "depth"), hidden_size=g(vc, "hidden_size"),
                                                   patch_size=g(vc, "patch_size"), spatial_merge_size=g(vc, "spatial_merge_size"),
                                                   temporal_patch_size=g(vc, "temporal_patch_size"), out_hidden_size=g(vc, "out_hidden_size"),
                                                   deepstack_visual_indexes=g(vc, "deepstack_visual_indexes")),
        padding_side=scorer.processor.tokenizer.padding_side,
        **extra_info,
    )
    return json.loads(json.dumps(snap, default=str))


def describe(scorer, by_id, ids):
    """One rendered prompt with its input_ids, the input layout of the parity items, and the config
    snapshot. Read-only: these are the facts section 12 of the brief asks to confirm."""
    tok = scorer.processor.tokenizer
    it0 = by_id[ids[0]]
    p0 = data.prompt_text(it0["captions"]["nonvisual"], it0["question"])
    img0 = Image.open(config.IMG_DIR / f"{it0['lccn']}.jpg").convert("RGB")
    print("--- rendered prompt (first parity item, nonvisual) ---\n" + scorer.render(p0) + "\n------", flush=True)
    _, inp = scorer.final_hidden([p0], [img0])
    ii = inp["input_ids"][0].tolist()
    img_id = scorer.model.model.config.image_token_id
    n_img = sum(t == img_id for t in ii)
    first = ii.index(img_id)
    print("input keys:", {k: (tuple(v.shape), str(v.dtype)) for k, v in inp.items()})
    print("image size (w, h):", img0.size, "image_grid_thw:", inp["image_grid_thw"].tolist(), "image tokens:", n_img,
          "sequence length:", len(ii), "one contiguous image run:", ii[first:first + n_img] == [img_id] * n_img)
    print("input_ids before the image:", ii[:first], "->", repr(tok.decode(ii[:first])))
    print("input_ids after the image:", ii[first + n_img:], "->", repr(tok.decode(ii[first + n_img:])))
    print("tokens after the image, one by one:", [tok.decode([t]) for t in ii[first + n_img:]])
    ip = scorer.processor.image_processor
    ms, ps = getattr(ip, "merge_size", None), getattr(ip, "patch_size", None)
    layout = []
    for i in ids:
        it = by_id[i]
        im = Image.open(config.IMG_DIR / f"{it['lccn']}.jpg").convert("RGB")
        _, inp = scorer.final_hidden([data.prompt_text("", it["question"])], [im])
        t, gh, gw = inp["image_grid_thw"][0].tolist()
        n = int((inp["input_ids"][0] == img_id).sum())
        row = dict(item=i, image_wh=list(im.size), grid_thw=[t, gh, gw], n_image_tokens=n,
                   seq_len=int(inp["input_ids"].shape[1]), pixel_values_shape=list(inp["pixel_values"].shape))
        if ms and ps:
            row.update(rows=gh // ms, cols=gw // ms, resized_wh=[gw * ps, gh * ps],
                       tokens_equal_grid=(n == t * gh * gw // ms ** 2))
        layout.append(row)
    print("layout of the 20 parity items (no caption):")
    for row in layout:
        print("  ", row)
    nt = [r["n_image_tokens"] for r in layout]
    snap = snapshot(scorer, dict(example_layout=layout[:3], n_image_tokens_range_parity_items=[min(nt), max(nt)]))
    (REPO / "internals" / "config_snapshot.json").write_text(json.dumps(snap, indent=1) + "\n")
    print("--- config snapshot ---\n" + json.dumps(snap, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batched", action="store_true", help="also run the DJ-batching diagnostic")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    items = data.load_items()
    for it in items:  # as scripts/run.py does
        it["captions"]["asserted"] = data.assertion(it["x"])
    by_id = {it["id"]: it for it in items}
    matched = extra.matched(items)
    assert len(matched) == 208 and len({it["lccn"] for it in matched}) == 78, (len(matched), len({it["lccn"] for it in matched}))
    ids = sorted(it["id"] for it in matched)[:20]
    listed = (REPO / "internals" / "parity_items.txt").read_text().split()
    assert listed == ids, "internals/parity_items.txt is not the first 20 matched ids in sorted order"

    dj_rows = read_jsonl(config.OUT_DIR / "erase.jsonl")
    dj = {r["key"]: r for r in dj_rows}
    keys = [f"{i}|{c}|{v}" for i in ids for c in CONDS for v in VARIANTS]
    assert all(k in dj for k in keys)

    print(f"torch {torch.__version__} transformers {transformers.__version__} cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0)}", flush=True)
    scorer = YesNoScorer()  # DJ's loader, unmodified

    try:  # diagnostics only: nothing in describe() may stop the parity run
        describe(scorer, by_id, ids)
    except Exception:
        import traceback
        traceback.print_exc()
        print("describe() failed; continuing with the parity run", flush=True)

    # ---- Parity A: one prompt per call
    raw_p = RES / "parity_env.jsonl"
    done = {r["key"]: r for r in read_jsonl(raw_p)}
    t0 = time.time()
    with open(raw_p, "a") as f:
        for i in ids:
            it = by_id[i]
            img = Image.open(config.IMG_DIR / f"{it['lccn']}.jpg").convert("RGB")
            imgs = {"orig": img, "erased": perturb.blur_boxes(img, it["boxes"])}
            for c in CONDS:
                prompt = data.prompt_text(it["captions"][c], it["question"])
                for v in VARIANTS:
                    k = f"{i}|{c}|{v}"
                    if k in done:
                        continue
                    r = scorer.score([prompt], [imgs[v]])[0]
                    done[k] = dict(key=k, item=i, cond=c, variant=v, **r)
                    f.write(json.dumps(done[k]) + "\n"); f.flush()
    print(f"single-prompt passes done in {time.time() - t0:.1f}s", flush=True)
    rows = [dict(key=k, ld_mine=done[k]["logodds"], ld_dj=dj[k]["logodds"], diff=round(done[k]["logodds"] - dj[k]["logodds"], 4))
            for k in keys]
    with open(REP / "parity_env.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "ld_mine", "ld_dj", "diff"])
        w.writeheader(); w.writerows(rows)
    s = stats([r["diff"] for r in rows])
    print("\n=== Parity A (one prompt per call) ===")
    print(f"rows {s['n']}  median|diff| {s['median']:.4f}  mean {s['mean']:.4f}  p90 {s['p90']:.4f}  max {s['max']:.4f}")
    for c in CONDS:
        for v in VARIANTS:
            sub = [r for r in rows if r["key"].endswith(f"|{c}|{v}")]
            ss = stats([r["diff"] for r in sub])
            print(f"  {c:10s} {v:7s} n={ss['n']:3d} mean_mine={np.mean([r['ld_mine'] for r in sub]):+7.3f} "
                  f"mean_dj={np.mean([r['ld_dj'] for r in sub]):+7.3f} median|diff|={ss['median']:.4f} max={ss['max']:.4f}")
    signed = [r["diff"] for r in rows]
    print(f"signed diff: mean {np.mean(signed):+.4f}, sd {np.std(signed):.4f}")
    sign_flip = sum((r["ld_mine"] > 0) != (r["ld_dj"] > 0) for r in rows)
    top_same = sum(done[k]["top_token"] == dj[k]["top_token"] for k in keys)
    print(f"answers (sign of log-odds) that differ: {sign_flip} of {len(rows)}; top token equal: {top_same} of {len(rows)}")
    worst = sorted(rows, key=lambda r: -abs(r["diff"]))[:5]
    print("largest five:", [(r["key"], r["ld_mine"], r["ld_dj"], r["diff"]) for r in worst])

    # ---- diagnostic: DJ's own batches
    if args.batched:
        spec = importlib.util.spec_from_file_location("dj_run", REPO / "scripts" / "run.py")
        dj_run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dj_run)
        jobs = [j for j in dj_run.make_jobs("erase", items, None, "exist") if j["cond"] != "asserted"]
        file_keys = [r["key"] for r in dj_rows]
        n1 = next((n for n, r in enumerate(dj_rows) if r["cond"] == "asserted"), len(dj_rows))
        order_ok = file_keys[:n1] == [j["key"] for j in jobs] and all(r["cond"] == "asserted" for r in dj_rows[n1:])
        print(f"\n=== Diagnostic: DJ's batches ===\nerase.jsonl row order equals make_jobs order for the "
              f"{n1} round-1 rows, with the asserted rows appended after them: {order_ok}")
        if order_ok:
            want = set(keys)
            starts = [b for b in range(0, len(jobs), 8) if any(j["key"] in want for j in jobs[b:b + 8])]
            raw_b = RES / "parity_env_batched.jsonl"
            doneb = {r["key"]: r for r in read_jsonl(raw_b)}
            t0 = time.time()
            with open(raw_b, "a") as f:
                for b in starts:
                    batch = jobs[b:b + 8]
                    if all(j["key"] in doneb for j in batch):
                        continue
                    res = scorer.score([j["prompt"] for j in batch], [dj_run.render_image(j["lccn"], j["image"]) for j in batch])
                    for j, r in zip(batch, res):
                        doneb[j["key"]] = dict(key=j["key"], batch_start=b, **r)
                        f.write(json.dumps(doneb[j["key"]]) + "\n")
                    f.flush()
            allk = [j["key"] for b in starts for j in jobs[b:b + 8]]
            rb = [dict(key=k, ld_mine=doneb[k]["logodds"], ld_dj=dj[k]["logodds"],
                       diff=round(doneb[k]["logodds"] - dj[k]["logodds"], 4), in_parity_set=int(k in want)) for k in allk]
            with open(REP / "parity_env_batched.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["key", "ld_mine", "ld_dj", "diff", "in_parity_set"])
                w.writeheader(); w.writerows(rb)
            for name, sub in (("all rows of those batches", rb), ("the 120 parity keys", [r for r in rb if r["in_parity_set"]])):
                ss = stats([r["diff"] for r in sub])
                exact = sum(abs(r["diff"]) < 1e-4 for r in sub)
                print(f"{name}: n={ss['n']} exact to 4 decimals={exact} median|diff|={ss['median']:.4f} "
                      f"mean={ss['mean']:.4f} p90={ss['p90']:.4f} max={ss['max']:.4f}")
            print(f"{len(starts)} batches in {time.time() - t0:.1f}s")
            single_vs_batch = stats([done[k]["logodds"] - doneb[k]["logodds"] for k in keys])
            print(f"my single-prompt score against my batched score, 120 keys: median|diff|={single_vs_batch['median']:.4f} "
                  f"max={single_vs_batch['max']:.4f}")
        else:
            print("row order does not match, so DJ's batches cannot be rebuilt; diagnostic skipped")

    # ---- Done when
    print(f"\nDone-when: rows == 120: {s['n'] == 120}; median <= {MED_MAX}: {s['median'] <= MED_MAX}; max <= {ABS_MAX}: {s['max'] <= ABS_MAX}")
    assert s["n"] == 120, s
    assert s["median"] <= MED_MAX, f"median |diff| {s['median']:.4f} > {MED_MAX}"
    assert s["max"] <= ABS_MAX, f"max |diff| {s['max']:.4f} > {ABS_MAX}"
    print("PARITY A OK")


if __name__ == "__main__":
    main()
