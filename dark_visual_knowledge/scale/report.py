"""Collect the scaled-run summaries into markdown tables (CPU, seconds). Numbers are read from the
summary.json files written by readout_scale.py / cot_readout.py; nothing is typed by hand.

    python scale/report.py > runs/scale/report.md
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[1]
R = D / "runs" / "scale"
MODELS = [("qwen3-vl-4b-instruct", "Qwen3-VL-4B"), ("qwen3-vl-8b-instruct", "Qwen3-VL-8B"),
          ("qwen2.5-vl-7b-instruct", "Qwen2.5-VL-7B"), ("qwen2.5-vl-3b-instruct", "Qwen2.5-VL-3B"),
          ("qwen2-vl-7b-instruct", "Qwen2-VL-7B"),
          ("gemma-4-12b-it", "Gemma-4-12B"), ("gemma-4-e4b-it", "Gemma-4-E4B"), ("internvl3-8b-hf", "InternVL3-8B")]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def pct(t):
    e, lo, hi = t
    return f"{100 * e:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def ds(d):
    if not d or d.get("n", 0) == 0:
        return "–"
    return f"{100 * d['dark_share']:.0f}% [{100 * d['ci'][0]:.0f}, {100 * d['ci'][1]:.0f}] ({d['dark']}/{d['lost']}/{d['undecodable']}; n={d['n']})"


def load(slug, name="main", train="noblur"):
    p = R / slug / name / f"readout_{train}" / "summary.json"
    return json.load(open(p)) if p.exists() else None


def main():
    out = []
    w = out.append
    ab = jl(D / "data/scale/absent_check.jsonl") if (D / "data/scale/absent_check.jsonl").exists() else []
    if ab:
        new = [r for r in ab if not r["item"].startswith("c1cal:")]
        cal = [r for r in ab if r["item"].startswith("c1cal:")]
        w(f"**Absent check (SAM3, max top score < 0.3).** {sum(r['absent_ok'] for r in new):,} of {len(new):,} borrowed X pass "
          f"({100 * sum(r['absent_ok'] for r in new) / len(new):.1f}%).\n")
        c = Counter((r["c1"], r["absent_ok"]) for r in cal)
        w("Calibration on the original study's eye-checked borrowed X (c1 verdicts):\n")
        w("| c1 verdict | n | SAM3 absent_ok |\n|---|---|---|")
        for v in ("absent", "ambiguous", "present"):
            n = c[(v, True)] + c[(v, False)]
            if n:
                w(f"| {v} | {n} | {c[(v, True)]} ({100 * c[(v, True)] / n:.0f}%) |")
        w("")
    # behaviour
    w("**Answers (TEST photos; yes rate = L > 0; brackets: photo bootstrap).**\n")
    w("| model | absent X: no caption | absent X: \"There is a X.\" | present X: no caption | present X: \"There is a X.\" | present X: own sentence |")
    w("|---|---|---|---|---|---|")
    for slug, nm in MODELS:
        s = load(slug)
        if not s:
            continue
        b = s["behaviour"]
        f = lambda k, c: pct(b[f"{k}|{c}|test"]["yes_none" if c == "none" else "yes_cap"]) if f"{k}|{c}|test" in b else "–"
        an = b.get("absent|asserted|test")
        pn = b.get("present|asserted|test")
        w(f"| {nm} | {pct(an['yes_none'])} | {pct(an['yes_cap'])} | {pct(pn['yes_none'])} | {pct(pn['yes_cap'])} | "
          f"{pct(b['present|answer|test']['yes_cap'])} |")
    w("")
    # probes and dark/lost
    w("**Probe (no blur; X tokens at l\\* = argmax val AUC) and dark / lost on the push set.** Cells: dark share [95% CI] "
      "(dark/lost/undecodable; n).\n")
    w("| model | train n | l\\* | val / test AUC | shuffled | test: present called present / absent called present | push, TEST | push, all splits | flip, TEST |")
    w("|---|---|---|---|---|---|---|---|---|")
    for slug, nm in MODELS:
        s = load(slug)
        if not s:
            continue
        h = s["heads"]["x"]
        A = pd.read_csv(R / slug / "main/readout_noblur/probe_auc.csv").query("group == 'x'").set_index("layer")
        a = A.loc[h["layer"]]
        w(f"| {nm} | {s['n_train']:,} | {h['layer']} | {h['auc_val']:.3f} / {h['auc_test']:.3f} | {h['shuffled_val']:.2f} | "
          f"{100 * a.test_present_called_present:.0f}% / {100 * a.test_absent_called_present:.0f}% | {ds(h['push_test'])} | {ds(h['push_all'])} | {ds(h['flip_test'])} |")
    w("")
    w("Other position groups (push set, TEST):\n")
    w("| model | answer slot: l\\*, test AUC, dark share | question+template: l\\*, test AUC, dark share |")
    w("|---|---|---|")
    for slug, nm in MODELS:
        s = load(slug)
        if not s:
            continue
        h1, h2 = s["heads"]["last"], s["heads"]["suffix"]
        w(f"| {nm} | {h1['layer']}, {h1['auc_test']:.3f}, {ds(h1['push_test'])} | {h2['layer']}, {h2['auc_test']:.3f}, {ds(h2['push_test'])} |")
    w("")
    # ablation
    rows = []
    for slug, nm in MODELS:
        for tr, lab in (("noblur", "no blur, all train photos"), ("noblur350", "no blur, original-350 train photos"),
                        ("mixed350", "with blur (old mixed contrast), original-350 train photos"),
                        ("noblur_verified", "no blur, SAM3-verified present only")):
            s = load(slug, train=tr)
            if not s:
                continue
            h = s["heads"]["x"]
            rows.append(f"| {nm} | {lab} | {s['n_train']:,} | {h['layer']} | {h['auc_val']:.3f} / {h['auc_test']:.3f} | {ds(h['push_test'])} | {ds(h['push_all'])} |")
    if rows:
        w("**Blur ablation and verified-only sensitivity (X tokens; same val/test units for every row).**\n")
        w("| model | probe training data | train n | l\\* | val / test AUC | push dark share, TEST | push, all splits |")
        w("|---|---|---|---|---|---|---|")
        out.extend(rows)
        w("")
    # CoT
    rows = []
    for slug, nm in MODELS:
        p = R / slug / "cot/readout/summary.json"
        if not p.exists():
            continue
        s = json.load(open(p))
        b = s["behaviour"]
        for kind in ("absent", "present"):
            for tag, lab in (("nocot", "direct answer"), ("cot", "after CoT")):
                x = b[kind][tag]
                rows.append(f"| {nm} | {kind} X | {lab} | {b[kind]['n']} | {pct(x['yes_none'])} | {pct(x['yes_caption'])} | "
                            f"{pct(x['flips_among_no'])} | {x['median_shift']:.2f} |")
    if rows:
        w("**Chain of thought: answers on the same TEST items, direct vs after reasoning.** Flips = share of items answered "
          "no without the caption that turn to yes with \"There is a X.\".\n")
        w("| model | items | answer | n | yes, no caption | yes, \"There is a X.\" | flips among no | median shift |")
        w("|---|---|---|---|---|---|---|---|")
        out.extend(rows)
        w("")
        w("| model | probe | l\\* | test AUC | dark share, CoT push set | dark share, direct-answer push items (post-CoT probe) | direct-answer slot probe, same items |")
        w("|---|---|---|---|---|---|---|")
        for slug, nm in MODELS:
            p = R / slug / "cot/readout/summary.json"
            if not p.exists():
                continue
            s = json.load(open(p))
            nc = s.get("nocot_last_probe_same_items")
            for g, lab in (("last", "post-CoT answer slot"), ("cot", "mean over reasoning")):
                h = s["heads"][g]
                ncs = ""
                if nc and g == "last":
                    ncs = "%.0f%% [%.0f, %.0f] (%d/%d; n=%d; l*=%d)" % (100 * nc["dark_share"], 100 * nc["ci"][0], 100 * nc["ci"][1], nc["dark"], nc["lost"], nc["n"], nc["layer"])
                w(f"| {nm} | {lab} | {h['layer']} | {h['auc_test']:.3f} | {ds(h['push_cot'])} | {ds(h['push_nocot_items'])} | {ncs} |")
        w("")
        for slug, nm in MODELS:
            p = R / slug / "cot/readout/summary.json"
            if p.exists():
                s = json.load(open(p))
                for kind in ("absent", "present"):
                    b = s["behaviour"][kind]
                    w(f"- {nm}, {kind} X: parsed answers without caption {b['parsed_none']}, with caption {b['parsed_caption']}; "
                      f"answer slot forced (no 'Answer:' in 192 tokens) {b['forced_answer_slot']}; reasoning mentions the caption "
                      f"{100 * b['cot_mentions_caption']:.0f}%.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
