"""R1 steps 5 to 7: timing, E0, and internals/report/e0.json.

E0, on the 208 matched items and their absent partners, leaving out any partner whose c1 verdict
is `present`:
  - clean and K-full(all) under none, for present and absent items;
  - clean and K-full(all) under answer and asserted, for present items.
K-full(all): no position after the image can read any image token, in every layer and head.

Output: internals/report/e0.json (summary only; no per-item table is written). Timing is printed
for LOG.md. Done when: knocked-out balanced accuracy under none is between 40% and 60%.

    sbatch internals/slurm/gpu_py.sh internals/scripts/r1_e0.py
"""
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import analysis as A  # noqa: E402
import harness as H  # noqa: E402

N_TIMED = 100


def time_passes(h, by_id):
    """R1 step 5: passes per second for 100 passes with K-full(evidence), on the 20 parity items under none."""
    ids = (REPO / "internals" / "parity_items.txt").read_text().split()
    prep = []
    t0 = time.time()
    for i in ids:
        it = by_id[i]
        inputs, pos = h.prepare(it, "none", H.open_image(it["lccn"]))
        tg = h.targets(pos, H.control_sets(it, pos["rows"], pos["cols"]))
        prep.append(dict(inputs=inputs, pos=pos, E=tg["evidence"]))
    t_prep = (time.time() - t0) / len(ids)
    for p in prep:
        p["vision"] = h.encode(p["inputs"])

    def rate(fn):
        for p in prep[:5]:
            fn(p)
        torch.cuda.synchronize()
        t = time.time()
        for k in range(N_TIMED):
            fn(prep[k % len(prep)])
        torch.cuda.synchronize()
        return N_TIMED / (time.time() - t)

    out = dict(
        n_passes=N_TIMED,
        clean=rate(lambda p: h.run(p["inputs"])),
        k_full_evidence=rate(lambda p: h.run(p["inputs"], edits=[H.k_full(p["pos"], p["E"])])),
        k_full_evidence_vision_reused=rate(lambda p: h.run(p["inputs"], edits=[H.k_full(p["pos"], p["E"])], vision=p["vision"])),
        seconds_to_build_one_input=t_prep,
        mean_sequence_length=float(np.mean([p["pos"]["S"] for p in prep])),
    )
    print("timing (passes per second, forward only, batch size 1):", json.dumps(A.r3(out)), flush=True)
    del prep
    torch.cuda.empty_cache()
    return out


def mean_ci(df, col):
    m, lo, hi = A.boot_mean(df, col)
    return dict(mean=m, ci95=[lo, hi])


def share_ci(df, flag):
    d = df.assign(_k=flag.astype(float), _n=1.0)
    v, lo, hi = A.boot_ratio(d, lambda s: s["_k"] / s["_n"], ["_k", "_n"])
    return dict(share=v, ci95=[lo, hi], count=int(flag.sum()), n=int(len(df)))


def balanced_accuracy(d, col):
    yes = d[col] > 0
    dd = d.assign(tp=(yes & (d.kind == "present")).astype(float), tn=(~yes & (d.kind == "absent")).astype(float),
                  np_=(d.kind == "present").astype(float), na_=(d.kind == "absent").astype(float))
    v, lo, hi = A.boot_ratio(dd, lambda s: (s["tp"] / s["np_"] + s["tn"] / s["na_"]) / 2, ["tp", "tn", "np_", "na_"])
    return dict(value=v, ci95=[lo, hi], yes_rate_present=float(dd.tp.sum() / dd.np_.sum()),
                no_rate_absent=float(dd.tn.sum() / dd.na_.sum()))


@torch.inference_mode()
def main():
    print(f"free space on scratch: {H.require_free_space():.1f} GB")
    items = H.load_items()
    by_id = {it["id"]: it for it in items}
    matched = H.matched_items(items)
    c1 = H.verdicts("c1", "verdict")
    text, erase, gblur = H.dj_rows("textonly.jsonl"), H.dj_rows("erase.jsonl"), H.dj_rows("globalblur.jsonl")
    h = H.load()
    print(f"torch {torch.__version__} transformers {transformers.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"attention: language model {h.lm.config._attn_implementation}, vision tower {h.core.visual.config._attn_implementation}", flush=True)
    timing = time_passes(h, by_id)

    rows, left_out = [], []
    t0 = time.time()
    for n, it in enumerate(matched):
        img = H.open_image(it["lccn"])
        todo = [(it, c) for c in ("none", "answer", "asserted")]
        partner = by_id[H.partner_id(it["id"])]
        assert partner["lccn"] == it["lccn"] and partner["kind"] == "absent"
        if c1.get(partner["id"]) == "present":
            left_out.append(partner["id"])
        else:
            todo.append((partner, "none"))
        for item, cond in todo:
            inputs, pos = h.prepare(item, cond, img)
            clean = h.run(inputs)
            ko = h.run(inputs, edits=[H.k_full(pos, pos["image_pos"])])
            key = f"{item['id']}|{cond}"
            rows.append(dict(
                item=item["id"], lccn=item["lccn"], kind=item["kind"], cond=cond,
                ld_clean=clean["ld"], ld_ko_all=ko["ld"], yesno_clean=clean["top_is_yesno"], yesno_ko=ko["top_is_yesno"],
                top_clean=clean["top_token"], top_ko=ko["top_token"],
                dj_textonly=text[f"{key}|text"]["logodds"], dj_orig=erase[f"{key}|orig"]["logodds"],
                dj_grey=gblur[f"{key}|gblur5"]["logodds"] if f"{key}|gblur5" in gblur else np.nan,
                c1=c1.get(item["id"], "unchecked") if item["kind"] == "absent" else ""))
        if n % 25 == 0:
            print(f"  {n + 1} of {len(matched)} items, {2 * len(rows)} passes, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    n_pass = 2 * len(df)
    print(f"E0: {n_pass} passes in {time.time() - t0:.0f}s ({n_pass / (time.time() - t0):.2f} per second with input building)", flush=True)
    assert not df[["ld_clean", "ld_ko_all"]].isna().any().any()

    none = df[df.cond == "none"]
    pres, absn = none[none.kind == "present"], none[none.kind == "absent"]
    assert len(pres) == 208 and len(absn) == 208 - len(left_out)

    def corr(d, a, b):
        sp = A.boot_stat(d, [a, b], lambda v: A.spearman(v[a], v[b]))
        pe = A.boot_stat(d, [a, b], lambda v: A.pearson(v[a], v[b]))
        return dict(spearman=dict(value=sp[0], ci95=[sp[1], sp[2]]), pearson=dict(value=pe[0], ci95=[pe[1], pe[2]]))

    def cell(d):
        """One group of items under one caption: the clean pass, K-full(all), and DJ's scores for the same items."""
        dd = d.assign(loss_all=d.ld_clean - d.ld_ko_all, ko_minus_text=d.ld_ko_all - d.dj_textonly, ko_minus_grey=d.ld_ko_all - d.dj_grey)
        yes_c, yes_k = d.ld_clean > 0, d.ld_ko_all > 0
        grey = bool(d.dj_grey.notna().all())
        return dict(
            n=int(len(d)),
            ld_clean=mean_ci(d, "ld_clean"), ld_ko_all=mean_ci(d, "ld_ko_all"), loss_all=mean_ci(dd, "loss_all"),
            yes_clean=share_ci(d, yes_c), yes_knocked_out=share_ci(d, yes_k),
            yes_to_no=int((yes_c & ~yes_k).sum()), no_to_yes=int((~yes_c & yes_k).sum()),
            dj_orig=mean_ci(d, "dj_orig"),
            dj_textonly=mean_ci(d, "dj_textonly"), dj_textonly_yes=share_ci(d, d.dj_textonly > 0),
            ld_ko_all_minus_dj_textonly=mean_ci(dd, "ko_minus_text"),
            ld_ko_all_with_dj_textonly=corr(d, "ld_ko_all", "dj_textonly"),
            dj_grey_frame=mean_ci(d, "dj_grey") if grey else None,
            dj_grey_frame_yes=share_ci(d, d.dj_grey > 0) if grey else None,
            ld_ko_all_minus_dj_grey_frame=mean_ci(dd, "ko_minus_grey") if grey else None,
        )

    out = dict(
        task="R1 E0", date=datetime.date.today().isoformat(), model=H.config.MODEL_ID,
        versions=dict(torch=torch.__version__, transformers=transformers.__version__), gpu=torch.cuda.get_device_name(0),
        attention=dict(language_model=h.lm.config._attn_implementation, vision_tower=h.core.visual.config._attn_implementation),
        intervention="K-full(all): sources = every position after the last image token, targets = every image token, all layers and heads",
        intervals="bootstrap over photos, 10,000 resamples, 95% percentile, seed 0",
        columns=dict(
            ld_clean="harness, no edit", ld_ko_all="harness, K-full(all)", loss_all="ld_clean - ld_ko_all, same item",
            dj_orig="DJ's score with the original image (erase.jsonl, batches of 8)",
            dj_textonly="DJ's score with no image in the prompt (textonly.jsonl)",
            dj_grey_frame="DJ's score with a blank grey image (globalblur.jsonl, gblur5; none and asserted only)"),
        n=dict(present=int(len(pres)), absent=int(len(absn)), photos=int(none.lccn.nunique()), passes=int(n_pass),
               absent_left_out_c1_present=len(left_out),
               absent_c1=absn.c1.value_counts().to_dict()),
        none=dict(
            balanced_accuracy=dict(
                clean=balanced_accuracy(none, "ld_clean"), knocked_out=balanced_accuracy(none, "ld_ko_all"),
                dj_original_image_batched=balanced_accuracy(none, "dj_orig"), dj_text_only=balanced_accuracy(none, "dj_textonly"),
                dj_blank_grey_image=balanced_accuracy(none, "dj_grey"),
                absent_without_c1_ambiguous=dict(
                    clean=balanced_accuracy(none[none.c1 != "ambiguous"], "ld_clean"),
                    knocked_out=balanced_accuracy(none[none.c1 != "ambiguous"], "ld_ko_all"))),
            present=cell(pres), absent=cell(absn), pooled=cell(none),
        ),
    )

    # Q4: under answer and asserted, present items
    p_none = pres[["item", "ld_clean", "ld_ko_all", "dj_textonly", "dj_orig", "dj_grey"]]
    for cond in ("answer", "asserted"):
        d = df[(df.cond == cond) & (df.kind == "present")]
        j = d.merge(p_none, on="item", suffixes=("", "_none"), validate="one_to_one")
        assert len(d) == 208 and len(j) == 208
        j = j.assign(push_ko=j.ld_ko_all - j.ld_ko_all_none, push_clean=j.ld_clean - j.ld_clean_none,
                     push_text=j.dj_textonly - j.dj_textonly_none, push_dj_orig=j.dj_orig - j.dj_orig_none,
                     push_grey=j.dj_grey - j.dj_grey_none)
        out[cond] = dict(
            present=cell(d),
            caption_push_over_none=dict(
                note="mean over items of the score under this caption minus the score under none, same item",
                image_knocked_out=mean_ci(j, "push_ko"), image_readable_harness=mean_ci(j, "push_clean"),
                dj_original_image=mean_ci(j, "push_dj_orig"), dj_text_only=mean_ci(j, "push_text"),
                dj_blank_grey_image=mean_ci(j, "push_grey") if j.push_grey.notna().all() else None),
        )

    out["top_token_not_yes_or_no"] = dict(
        knocked_out=dict(all=share_ci(df, ~df.yesno_ko),
                         **{f"{k}_{c}": share_ci(g, ~g.yesno_ko) for (k, c), g in df.groupby(["kind", "cond"])}),
        clean=dict(all=share_ci(df, ~df.yesno_clean)),
        top_tokens_knocked_out=df.top_ko.value_counts().head(8).to_dict(),
    )
    out["timing_passes_per_second"] = timing
    ba = out["none"]["balanced_accuracy"]["knocked_out"]["value"]
    out["done_when"] = dict(knocked_out_balanced_accuracy_under_none=ba, between_0_40_and_0_60=bool(0.40 <= ba <= 0.60))

    H.require_free_space()
    H.REPORT.mkdir(parents=True, exist_ok=True)
    (H.REPORT / "e0.json").write_text(json.dumps(A.r3(out), indent=1) + "\n")
    print(json.dumps(A.r3(out), indent=1))
    print(f"wrote {H.REPORT / 'e0.json'}; free space on scratch: {H.free_gb():.1f} GB")
    assert 0.40 <= ba <= 0.60, f"knocked-out balanced accuracy under none is {ba:.3f}, outside 0.40 to 0.60"
    print("E0 OK")


if __name__ == "__main__":
    main()
