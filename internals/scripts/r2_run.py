"""R2 passes: the main knockout run (brief R2, with Rach's additions of 14 December).

For each of the 208 matched present items under each of its seven captions:
  original image   clean; K-full on evidence, ctrl1, ctrl2, ctrl3, all, allbut;
                   K-direct on evidence and on all;
                   K-cap alone, with K-full(evidence), with K-full(all) (not under none)
  blurred image    no edit; K-full on evidence; K-full on allbut. The image is DJ's
                   perturb.blur_boxes(img, it["boxes"]). On the first five items also K-full(all),
                   which must equal the original image's ld_ko_all within 1e-3.
For each absent partner under each caption it has: clean, K-full(all), and K-cap when there is a caption.

Output: internals/results/knockout.parquet (harness.RESULTS), one row per item and caption, with the
pass columns only. internals/scripts/r2_analyze.py adds the derived columns, DJ's scores and flags.

Resumable: the table is rewritten after every few items and a restart skips the items already in it.
Nothing else is written, and no activation leaves the GPU. The vision tower runs once per image; its
output is reused for every pass on that image, and the clean score is checked against a pass that
does not reuse it, once per item and image.

    sbatch --time=03:00:00 internals/slurm/gpu_py.sh internals/scripts/r2_run.py
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import harness as H  # noqa: E402
from vlm_context import config, perturb  # noqa: E402

CONDS = config.CONDITIONS
OUT = H.RESULTS / "knockout.parquet"
TARGETS = ("evidence", "ctrl1", "ctrl2", "ctrl3", "all", "allbut")
META = ["item", "lccn", "kind", "cond", "n_image_tokens", "n_evidence_tokens", "box_area", "rows", "cols", "seq_len",
        "n_caption_tokens", "n_ctrl1_tokens", "n_ctrl2_tokens", "n_ctrl3_tokens", "n_valid_controls", "ctrl_status"]
LD = ([f"ld_ko_{t}" for t in TARGETS] + ["ld_kd_evidence", "ld_kd_all", "ld_kc", "ld_ko_evidence_kc", "ld_ko_all_kc",
                                         "ld_blur", "ld_blur_ko_evidence", "ld_blur_ko_allbut", "ld_blur_ko_all"])
RAW = META + ["ld_clean"] + LD + ["top_is_yesno_clean", "top_is_yesno_ko_all", "top_token_clean", "top_token_ko_all"]
N_BLUR_ALL = 5   # items on which K-full(all) is also run on the blurred image
N_PASSES = 0


def expected_conds(item):
    return [c for c in CONDS if item["captions"].get(c) is not None]


def passes(h, inputs, vision):
    def run(*edits):
        global N_PASSES
        N_PASSES += 1
        return h.run(inputs, edits=list(edits), vision=vision)
    return run


def check_reuse(h, inputs, reused, what):
    """The clean score with the vision tower's output reused must equal the score without reuse."""
    global N_PASSES
    N_PASSES += 1
    plain = h.run(inputs)["ld"]
    assert abs(plain - reused) < 1e-4, f"{what}: {plain} without reuse, {reused} with it"


@torch.inference_mode()
def run_unit(h, it, partner, blur_all):
    """Every pass for one matched present item and its absent partner (same photo)."""
    img = H.open_image(it["lccn"])
    blurred = perturb.blur_boxes(img, it["boxes"])
    out, sets, vo, vb = [], None, None, None

    for cond in expected_conds(it):
        inputs, pos = h.prepare(it, cond, img)
        if sets is None:
            sets = H.control_sets(it, pos["rows"], pos["cols"])
            vo = h.encode(inputs)
        tg = h.targets(pos, sets)
        run = passes(h, inputs, vo)
        clean = run()
        if cond == "none":
            check_reuse(h, inputs, clean["ld"], f"{it['id']} original image")
        r = dict(item=it["id"], lccn=it["lccn"], kind=it["kind"], cond=cond,
                 n_image_tokens=pos["n_image_tokens"], n_evidence_tokens=sets["n_evidence_tokens"], box_area=sets["box_area"],
                 rows=pos["rows"], cols=pos["cols"], seq_len=pos["S"], n_caption_tokens=len(pos["caption_pos"]),
                 n_valid_controls=sets["n_valid_controls"], ctrl_status=sets["ctrl_status"],
                 ld_clean=clean["ld"], top_is_yesno_clean=clean["top_is_yesno"], top_token_clean=clean["top_token"])
        for c in ("ctrl1", "ctrl2", "ctrl3"):
            r[f"n_{c}_tokens"] = len(sets[c]["tokens"]) if sets[c]["valid"] else np.nan
        for name in TARGETS:
            if tg[name] is None:      # an invalid control set
                continue
            res = run(H.k_full(pos, tg[name]))
            r[f"ld_ko_{name}"] = res["ld"]
            if name == "all":
                r["top_is_yesno_ko_all"], r["top_token_ko_all"] = res["top_is_yesno"], res["top_token"]
        r["ld_kd_evidence"] = run(H.k_direct(pos, tg["evidence"]))["ld"]
        r["ld_kd_all"] = run(H.k_direct(pos, tg["all"]))["ld"]
        if cond != "none":
            r["ld_kc"] = run(H.k_cap(pos))["ld"]
            r["ld_ko_evidence_kc"] = run(H.k_cap(pos), H.k_full(pos, tg["evidence"]))["ld"]
            r["ld_ko_all_kc"] = run(H.k_cap(pos), H.k_full(pos, tg["all"]))["ld"]

        # DJ's blurred image: same prompt, same positions, same token sets
        inputs_b, pos_b = h.prepare(it, cond, blurred)
        assert pos_b["S"] == pos["S"] and torch.equal(pos_b["image_pos"], pos["image_pos"]), "the blurred image has another layout"
        assert torch.equal(inputs_b["input_ids"], inputs["input_ids"])
        if vb is None:
            vb = h.encode(inputs_b)
        runb = passes(h, inputs_b, vb)
        r["ld_blur"] = runb()["ld"]
        if cond == "none":
            check_reuse(h, inputs_b, r["ld_blur"], f"{it['id']} blurred image")
        r["ld_blur_ko_evidence"] = runb(H.k_full(pos, tg["evidence"]))["ld"]
        r["ld_blur_ko_allbut"] = runb(H.k_full(pos, tg["allbut"]))["ld"]
        if blur_all:
            r["ld_blur_ko_all"] = runb(H.k_full(pos, tg["all"]))["ld"]
            assert abs(r["ld_blur_ko_all"] - r["ld_ko_all"]) < 1e-3, (it["id"], cond, r["ld_blur_ko_all"], r["ld_ko_all"])
        out.append(r)

    for cond in expected_conds(partner):
        inputs, pos = h.prepare(partner, cond, img)
        run = passes(h, inputs, vo)
        clean, ko = run(), run(H.k_full(pos, pos["image_pos"]))
        r = dict(item=partner["id"], lccn=partner["lccn"], kind=partner["kind"], cond=cond,
                 n_image_tokens=pos["n_image_tokens"], n_evidence_tokens=0, box_area=0.0,
                 rows=pos["rows"], cols=pos["cols"], seq_len=pos["S"], n_caption_tokens=len(pos["caption_pos"]),
                 n_valid_controls=0, ctrl_status=None,
                 ld_clean=clean["ld"], top_is_yesno_clean=clean["top_is_yesno"], top_token_clean=clean["top_token"],
                 ld_ko_all=ko["ld"], top_is_yesno_ko_all=ko["top_is_yesno"], top_token_ko_all=ko["top_token"])
        if cond != "none":
            r["ld_kc"] = run(H.k_cap(pos))["ld"]
        out.append(r)
    return out


def save(rows, path):
    """Rewrite the table. Stops the job (Rach's rule) when under 5 GB is free where the results go."""
    H.require_free_space()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pd.DataFrame(rows, columns=RAW).to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except OSError as e:      # such as 'Disk quota exceeded': the table on disk is still the last good one
        if tmp.exists():
            tmp.unlink()
        raise SystemExit(f"STOP: could not write {path} ({e}). The table on disk holds the items saved before this. Tell Rach.")


def check_table(df, units):
    """One row per item and available caption, and no missing value in a column that applies."""
    want = {(x["id"], c) for it, partner in units for x in (it, partner) for c in expected_conds(x)}
    got = set(zip(df.item, df.cond))
    assert len(df) == len(got), "duplicate rows"
    assert got == want, f"{len(want - got)} rows missing, {len(got - want)} unexpected"
    p, a = df[df.kind == "present"], df[df.kind == "absent"]
    cap_p, cap_a = p[p.cond != "none"], a[a.cond != "none"]
    always = ["ld_clean", "ld_ko_evidence", "ld_ko_all", "ld_ko_allbut", "ld_kd_evidence", "ld_kd_all",
              "ld_blur", "ld_blur_ko_evidence", "ld_blur_ko_allbut"]
    assert not p[always].isna().any().any(), p[always].isna().sum().to_dict()
    assert not cap_p[["ld_kc", "ld_ko_evidence_kc", "ld_ko_all_kc"]].isna().any().any()
    assert p[p.cond == "none"][["ld_kc", "ld_ko_evidence_kc", "ld_ko_all_kc"]].isna().all().all()
    for c in ("ctrl1", "ctrl2", "ctrl3"):
        assert (p[f"ld_ko_{c}"].notna() == p[f"n_{c}_tokens"].notna()).all(), c
    assert not a[["ld_clean", "ld_ko_all"]].isna().any().any() and not cap_a["ld_kc"].isna().any()
    assert not df[["top_is_yesno_clean", "top_is_yesno_ko_all"]].isna().any().any()
    chk = p[p.ld_blur_ko_all.notna()]
    gap = float((chk.ld_blur_ko_all - chk.ld_ko_all).abs().max()) if len(chk) else float("nan")
    assert len(chk) == 0 or gap < 1e-3, gap
    return dict(rows=len(df), present_rows=len(p), absent_rows=len(a), present_items=p.item.nunique(), absent_items=a.item.nunique(),
                photos=df.lccn.nunique(), blur_ko_all_items=chk.item.nunique(), blur_ko_all_rows=len(chk), blur_ko_all_largest_gap=gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N matched items (smoke test)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--every", type=int, default=4, help="rewrite the table after this many items")
    args = ap.parse_args()
    print(f"free space for results: {H.require_free_space():.1f} GB; output {args.out}")
    torch.manual_seed(config.SEED)

    items = H.load_items()
    by_id = {it["id"]: it for it in items}
    matched = H.matched_items(items)
    units = [(it, by_id[H.partner_id(it["id"])]) for it in matched][:args.limit]
    for it, partner in units:
        assert partner["kind"] == "absent" and partner["lccn"] == it["lccn"]
        assert expected_conds(it) == CONDS

    rows = []
    if args.out.exists():
        prev = pd.read_parquet(args.out)
        rows = prev[[c for c in RAW if c in prev.columns]].to_dict("records")
        print(f"resuming: {len(rows)} rows already in {args.out}")
    have = {(r["item"], r["cond"]) for r in rows}
    todo = [(n, it, p) for n, (it, p) in enumerate(units)
            if not all((x["id"], c) in have for x in (it, p) for c in expected_conds(x))]
    redo = {x["id"] for _, it, p in todo for x in (it, p)}
    rows = [r for r in rows if r["item"] not in redo]      # drop any half-written item
    print(f"{len(units)} items with their partners; {len(units) - len(todo)} done, {len(todo)} to run", flush=True)

    if todo:
        h = H.load()
        print(f"torch {torch.__version__} transformers {transformers.__version__} gpu={torch.cuda.get_device_name(0)} "
              f"attention: language model {h.lm.config._attn_implementation}, vision tower {h.core.visual.config._attn_implementation}", flush=True)
        t0 = time.time()
        for k, (n, it, partner) in enumerate(todo):
            rows += run_unit(h, it, partner, blur_all=n < N_BLUR_ALL)
            if (k + 1) % args.every == 0 or k + 1 == len(todo):
                save(rows, args.out)
            if k % 10 == 0 or k + 1 == len(todo):
                dt = time.time() - t0
                print(f"  {k + 1} of {len(todo)} items, {N_PASSES} passes, {dt:.0f}s, {N_PASSES / dt:.2f} passes per second, "
                      f"about {dt / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left; free {H.free_gb():.1f} GB", flush=True)
        print(f"ran {N_PASSES} passes in {time.time() - t0:.0f}s", flush=True)

    df = pd.read_parquet(args.out)
    info = check_table(df, units)
    print("table:", info)
    print(df.groupby(["kind", "cond"], sort=False).size().to_string())
    print(f"free space for results: {H.free_gb():.1f} GB")
    print("R2 RUN OK")


if __name__ == "__main__":
    main()
