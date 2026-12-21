"""V1 Stages 3, 5 and 6: the core passes (sections 3, 8 and 10 of internals/V1_BRIEF.md).

Present item, every caption it has: 15 scores.
  original image   clean; block from every later position on E, ctrl1, ctrl2, ctrl3, every image token
                   outside E, every image token, E grown by one cell, ctrl1 grown by one cell;
                   block on E from the question and tail only (kd), from the vision-end token and the caption only (kr)
  edited image     no block, X's boxes blurred (perturb.blur_boxes), filled grey (perturb.grey_boxes), and a blank grey image
  no image         scorer.score([prompt], images=None)
Absent item, every caption: clean, every image token blocked, blank grey image, no image.

The vision tower runs once per image variant and is reused. Its output replaces the original's in the same
prompt: an edited image has the same size, so the text, the token grid and every position are the same.
--check asserts that against full passes on the edited images.

    sbatch internals/slurm/gpu_py.sh -I -B -u internals/scripts/v1_run.py --data coco --check 20
    sbatch internals/slurm/gpu_py.sh -I -B -u internals/scripts/v1_run.py --data coco --shard 0 --nshards 4
    sbatch internals/slurm/cpu_py.sh -I -B -u internals/scripts/v1_run.py --data coco --merge

Shard files are in internals/results/v1/parts/ and are rewritten every few items; a restarted job skips what
they hold. --merge checks that every row is there and writes internals/results/v1/<data>_core_<model>.parquet.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import base as B  # noqa: E402
import v1_data as V  # noqa: E402
from vlm_context import config, data, perturb  # noqa: E402

CTRL = ("ctrl1", "ctrl2", "ctrl3")
META = ["item", "item_key", "lccn", "kind", "cond", "x", "absent_kind", "category_id", "n_instances", "n_image_tokens", "n_evidence_tokens", "box_area",
        "rows", "cols", "seq_len", "n_caption_tokens", "n_ctrl1_tokens", "n_ctrl2_tokens", "n_ctrl3_tokens", "n_evidence_b1_tokens",
        "n_ctrl1_b1_tokens", "n_valid_controls", "ctrl_status"]
LD = ["ld_clean", "ld_ko_evidence", "ld_ko_ctrl1", "ld_ko_ctrl2", "ld_ko_ctrl3", "ld_ko_allbut", "ld_ko_all", "ld_ko_evidence_b1",
      "ld_ko_ctrl1_b1", "ld_kd_evidence", "ld_kr_evidence", "ld_blur", "ld_greyfill", "ld_greyimg", "ld_textonly"]
ABSENT_LD = ["ld_clean", "ld_ko_all", "ld_greyimg", "ld_textonly"]
TOP = [f"top_is_yesno_{c}" for c in ("clean", "ko_all", "greyimg", "textonly")] + ["top_token_clean"]
COLS = META + LD + TOP
N = dict(passes=0)


class Runner:
    """The passes for one image: its vision outputs, its token sets, and a counter."""

    def __init__(self, h, H, ds, it):
        self.h, self.H, self.ds, self.it = h, H, ds, it
        img = ds.open_image(it)
        self.images = {"orig": img, "greyimg": perturb.global_blur(img, "grey")}
        if it["kind"] == "present":
            self.images.update(blur=perturb.blur_boxes(img, it["boxes"]), greyfill=perturb.grey_boxes(img, it["boxes"]))
        self.vision, self.inputs_v = {}, {}
        first = h.prepare(it, "none", img)[0]
        for name, im in self.images.items():
            inp = first if name == "orig" else h.prepare(it, "none", im)[0]
            for k in ("input_ids", "image_grid_thw", "attention_mask"):
                assert inp[k].equal(first[k]), f"{it['id']}: the {name} image changes {k}"
            self.vision[name], self.inputs_v[name] = h.encode(inp), inp

    def prepare(self, item, cond):
        self.item, self.cond = item, cond
        self.inputs, self.pos = self.h.prepare(item, cond, self.images["orig"])
        return self.inputs, self.pos

    def run(self, *edits, image="orig", **kw):
        N["passes"] += 1
        return self.h.run(self.inputs, edits=list(edits), vision=self.vision[image], **kw)

    def full(self, image):
        """The same prompt on an edited image with nothing reused."""
        N["passes"] += 1
        return self.h.run(self.h.prepare(self.item, self.cond, self.images[image])[0])

    def textonly(self):
        N["passes"] += 1
        prompt = data.prompt_text(self.item["captions"][self.cond], B.item_question(self.item))
        return self.h.scorer.score([prompt], images=None)[0]


def meta(it, cond, pos, sets):
    r = dict(item=it["id"], item_key=V.item_key(it), lccn=it["lccn"], kind=it["kind"], cond=cond, x=it["x"], absent_kind=it.get("absent_kind"), category_id=it.get("category_id"),
             n_instances=it.get("n_instances"), n_image_tokens=pos["n_image_tokens"], n_evidence_tokens=0, box_area=0.0, rows=pos["rows"], cols=pos["cols"],
             seq_len=pos["S"], n_caption_tokens=len(pos["caption_pos"]), n_valid_controls=0)
    if sets:
        r.update(n_evidence_tokens=sets["n_evidence_tokens"], box_area=sets["box_area"], n_valid_controls=sets["n_valid_controls"],
                 ctrl_status=sets["ctrl_status"], n_evidence_b1_tokens=len(sets["evidence_b1"]),
                 n_ctrl1_b1_tokens=np.nan if sets["ctrl1_b1"] is None else len(sets["ctrl1_b1"]))
        for c in CTRL:
            r[f"n_{c}_tokens"] = len(sets[c]["tokens"]) if sets[c]["valid"] else np.nan
    return r


def common(rr, r):
    """The four passes every item gets."""
    H, pos = rr.H, rr.pos
    clean, ko, grey, text = rr.run(), rr.run(H.k_full(pos, pos["image_pos"])), rr.run(image="greyimg"), rr.textonly()
    r.update(ld_clean=clean["ld"], ld_ko_all=ko["ld"], ld_greyimg=grey["ld"], ld_textonly=text["logodds"], top_is_yesno_clean=clean["top_is_yesno"],
             top_is_yesno_ko_all=ko["top_is_yesno"], top_is_yesno_greyimg=grey["top_is_yesno"], top_is_yesno_textonly=text["top_is_yesno"],
             top_token_clean=clean["top_token"])


def run_unit(h, H, ds, it, partner, check=None):
    out, rr, sets = [], Runner(h, H, ds, it), None
    for cond in ds.conds(it):
        _, pos = rr.prepare(it, cond)
        if sets is None:
            sets = H.control_sets(it, pos["rows"], pos["cols"])
            sets.update(H.ring_sets(sets, pos["rows"], pos["cols"]))
        tg = h.targets(pos, sets)
        r = meta(it, cond, pos, sets)
        common(rr, r)
        for name in ("evidence", *CTRL, "allbut", "evidence_b1", "ctrl1_b1"):
            if tg[name] is not None:             # an invalid control set stays missing
                r[f"ld_ko_{name}"] = rr.run(H.k_full(pos, tg[name]))["ld"]
        r["ld_kd_evidence"] = rr.run(H.k_direct(pos, tg["evidence"]))["ld"]
        r["ld_kr_evidence"] = rr.run(H.k_relay(pos, tg["evidence"]))["ld"]
        r["ld_blur"], r["ld_greyfill"] = rr.run(image="blur")["ld"], rr.run(image="greyfill")["ld"]
        if check is not None:
            check(rr, r, tg)
        out.append(r)
    for cond in ds.conds(partner):
        _, pos = rr.prepare(partner, cond)
        r = meta(partner, cond, pos, None)
        common(rr, r)
        out.append(r)
    return out


class Checks:
    """The numbered checks of section 8, and three of the harness. Stops on the first failure."""

    def __init__(self, torch):
        self.worst, self.torch = {}, torch

    def see(self, name, gap, limit):
        n, w, _ = self.worst.get(name, (0, 0.0, limit))
        self.worst[name] = (n + 1, max(w, abs(gap)), limit)
        assert abs(gap) <= limit, f"CHECK FAILED: {name}: {gap} (limit {limit})"

    def __call__(self, rr, r, tg):
        H, pos, who = rr.H, rr.pos, f"{r['item']} {r['cond']}"
        none = self.torch.empty(0, dtype=self.torch.long)
        self.see("1. clean with the vision output reused, against no reuse", rr.full("orig")["ld"] - r["ld_clean"], 1e-4)
        for im, col in (("blur", "ld_blur"), ("greyfill", "ld_greyfill"), ("greyimg", "ld_greyimg")):
            self.see(f"1b. {im} image with its vision output in the original's prompt, against no reuse", rr.full(im)["ld"] - r[col], 1e-4)
        for im in ("blur", "greyimg"):
            self.see(f"2. every image token blocked: {im} image against the original", rr.run(H.k_full(pos, pos["image_pos"]), image=im)["ld"] - r["ld_ko_all"], 1e-3)
        self.see("3. a block with an empty target set, against clean", rr.run(H.k_full(pos, none))["ld"] - r["ld_clean"], 0.0)
        both = rr.run(H.k_relay(pos, tg["evidence"]), H.k_direct(pos, tg["evidence"]))["ld"]
        self.see("5. relay block and direct block together, against the full block on E", both - r["ld_ko_evidence"], 0.0)
        assert set(pos["image_pos"].tolist()) >= set(tg["evidence"].tolist()), who

    def report(self, rows):
        share = float(np.mean([r["top_is_yesno_clean"] for r in rows]))
        print("\n| Check | Comparisons | Largest gap | Limit |\n|---|---|---|---|")
        for k, (n, w, lim) in sorted(self.worst.items()):
            print(f"| {k} | {n} | {w:.1e} | {lim:g} |")
        print(f"| 4. top token is yes or no, clean rows | {len(rows)} | {100 * share:.1f}% | at least 99% |")
        assert share >= 0.99, f"CHECK FAILED: the top token is yes or no in {100 * share:.1f}% of clean rows"
        print("ALL CHECKS PASS")


def save(rows, path):
    B.require_free_space()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df = pd.DataFrame(rows, columns=COLS)
    for c in ("category_id", "n_instances"):
        df[c] = df[c].astype("float64")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def key_of(ds, u):
    return [(x["id"], c) for x in u for c in ds.conds(x)]


def read_parts(name):
    files = sorted(V.PARTS.glob(f"{name}.*.parquet"))
    return files, (pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame(columns=COLS))


def merge(ds, name):
    files, df = read_parts(name)
    want = [k for u in ds.units for k in key_of(ds, u)]
    df = V.one_copy(df, ["item", "cond"], LD)
    got = set(zip(df.item, df.cond))
    assert got == set(want), f"{len(set(want) - got)} rows missing, {len(got - set(want))} unexpected"
    ds.check_keys(df, name)
    df = df.set_index(["item", "cond"]).loc[want].reset_index()[COLS]
    P, A = df[df.kind == "present"], df[df.kind == "absent"]
    always = [c for c in LD if "ctrl" not in c]
    assert not P[always].isna().any().any(), P[always].isna().sum().to_dict()
    assert not A[ABSENT_LD].isna().any().any() and A[[c for c in LD if c not in ABSENT_LD]].isna().all().all()
    for c in CTRL:
        assert (P[f"ld_ko_{c}"].notna() == P[f"n_{c}_tokens"].notna()).all(), c
    assert (P.ld_ko_ctrl1_b1.notna() == P.ld_ko_ctrl1.notna()).all()
    print(f"{name}: {len(files)} part files, {len(df)} rows: {len(P)} present ({P.item.nunique()} items), {len(A)} absent ({A.item.nunique()} items), "
          f"{df.lccn.nunique()} images")
    print(df.groupby(["kind", "cond"], sort=False).size().to_string())
    for c in ("clean", "ko_all", "greyimg", "textonly"):
        s = df[f"top_is_yesno_{c}"].astype(float).mean()
        print(f"top token is yes or no, {c}: {100 * s:.2f}% of {len(df)} rows")
    assert df.top_is_yesno_clean.astype(float).mean() >= 0.99, "CHECK FAILED: top token is yes or no in under 99% of clean rows"
    if ds.name == "fsa" and V.slug() == "qwen3-vl-4b":      # Stage 5: every column shared with R2's table agrees within 1e-3
        old = pd.read_parquet(B.RESULTS / "knockout.parquet").set_index(["item", "cond"])
        new = df.set_index(["item", "cond"])
        both = new.index.intersection(old.index)
        shared = [c for c in COLS if c in old.columns and c in new.columns and pd.api.types.is_numeric_dtype(old[c]) and not pd.api.types.is_bool_dtype(old[c])]
        worst = {}
        for c in shared:
            a, b = new.loc[both, c].astype(float), old.loc[both, c].astype(float)
            assert (a.isna() == b.isna()).all(), f"{c}: missing in one table only"
            worst[c] = float((a - b).abs().max())
        print(f"against knockout.parquet, {len(both)} shared rows, largest gap per column: {({k: round(v, 6) for k, v in worst.items()})}")
        assert all(v < 1e-3 for v in worst.values()), "CHECK FAILED: a column shared with knockout.parquet differs"
    out = V.V1 / f"{name}.parquet"
    B.require_free_space()
    df.to_parquet(out, index=False)
    print(f"wrote {out}, {out.stat().st_size / 1e6:.2f} MB")
    print("MERGE OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["coco", "fsa"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--check", type=int, default=0, help="run the numbered checks on the first N present items, and keep their rows")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    ds, name = V.load(args.data), f"{args.data}_core_{V.slug()}"
    if args.merge:
        return merge(ds, name)

    print(f"free in home: {B.require_free_space():.1f} GB")
    path = V.PARTS / (f"{name}.check.parquet" if args.check else f"{name}.shard{args.shard}of{args.nshards}.parquet")
    done = read_parts(name)[1]
    ds.check_keys(done, name)
    have = set(zip(done.item, done.cond))
    rows = pd.read_parquet(path).to_dict("records") if path.exists() else []
    units = ds.units[:args.check] if args.check else ds.units[args.shard::args.nshards]
    todo = [u for u in units if args.check or not set(key_of(ds, u)) <= have]
    redo = {x["id"] for u in todo for x in u}
    rows = [r for r in rows if r["item"] not in redo]
    print(f"{name}: {len(units)} images in this job, {len(todo)} to run; output {path.name}", flush=True)
    if not todo:
        return print("V1 RUN OK (nothing to do)")

    ds.read_ahead(todo)
    import torch
    import transformers
    import harness as H
    torch.manual_seed(config.SEED)
    t_load = time.time()
    h = H.load()
    print(f"torch {torch.__version__} transformers {transformers.__version__} gpu={torch.cuda.get_device_name(0)} model={config.MODEL_ID} "
          f"attention: language model {h.lm.config._attn_implementation}, vision tower {h.core.visual.config._attn_implementation}; "
          f"{h.n_layers} layers x {h.n_heads} heads; loaded in {time.time() - t_load:.0f}s", flush=True)
    checks = Checks(torch) if args.check else None
    t0, new = time.time(), []
    with torch.inference_mode():
        for k, (it, partner) in enumerate(todo):
            new += run_unit(h, H, ds, it, partner, check=checks)
            if (k + 1) % args.every == 0 or k + 1 == len(todo):
                save(rows + new, path)
            if k % 25 == 0 or k + 1 == len(todo):
                dt = time.time() - t0
                print(f"  {k + 1} of {len(todo)} images, {N['passes']} passes, {dt:.0f}s, {N['passes'] / dt:.1f} passes per second, "
                      f"about {dt / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
    print(f"ran {N['passes']} passes in {time.time() - t0:.0f}s; peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if checks:
        checks.report(new)
    print("V1 RUN OK")


if __name__ == "__main__":
    main()
