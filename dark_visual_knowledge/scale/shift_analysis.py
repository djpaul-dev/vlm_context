"""Why the dark share depends on the probe: caption-induced shift of the probe score vs the class gap (CPU, seconds).

    python scale/shift_analysis.py > runs/scale/shift.md

For each model and probe variant (X tokens at its l*), on TEST:
  gap     = median score of present X minus median score of absent_ok X, no caption
  shift   = median (s_captioned - s_none) for absent_ok X with "There is a X." (and on the push set)
  AUC     present vs absent, both without caption, and both WITH "There is a X." (same-caption separation)
  called absent: share of absent_ok X below tau without and with the caption.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "runs" / "scale"
MODELS = [("qwen3-vl-4b-instruct", "Qwen3-VL-4B"), ("qwen3-vl-8b-instruct", "Qwen3-VL-8B"),
          ("qwen2.5-vl-7b-instruct", "Qwen2.5-VL-7B"), ("qwen2-vl-7b-instruct", "Qwen2-VL-7B"),
          ("qwen2.5-vl-3b-instruct", "Qwen2.5-VL-3B"),
          ("gemma-4-12b-it", "Gemma-4-12B"), ("gemma-4-e4b-it", "Gemma-4-E4B"), ("internvl3-8b-hf", "InternVL3-8B")]
VARS = ["noblur", "noblur_n700", "noblur_n1400", "noblur_n2800", "noblur350", "mixed350", "noblur_verified"]


def auc(a, b):
    r = np.argsort(np.argsort(np.r_[a, b], kind="mergesort"), kind="mergesort") + 1
    return (r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def main():
    print("| model | probe training | train n | l\\* | gap | caption shift on absent X (share of gap) | push set | AUC no caption | AUC both captioned | answer L AUC, both captioned | absent called absent: no caption -> caption | push dark share, TEST |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for slug, nm in MODELS:
        for v in VARS:
            d = R / slug / "main" / f"readout_{v}"
            if not (d / "summary.json").exists():
                continue
            S = json.load(open(d / "summary.json"))
            P = pd.read_csv(d / "pairs.csv")
            C = np.load(d / "calls.npz")
            thr = json.load(open(d / "thresholds.json"))
            li = S["heads"]["x"]["layer"]
            s0, s1, t = C[f"s0|x|{li}"], C[f"s1|x|{li}"], thr[f"x:{li}"]
            te = (P.split == "test").values
            ab = (te & (P.kind == "absent").values & (P.cond == "asserted").values & (P.absent_ok == True).values)  # noqa: E712
            pr = te & (P.kind == "present").values & (P.cond == "asserted").values
            push = ab & (P.L0 < 0).values & (P["shift"] >= 2).values
            gap = np.median(s0[pr]) - np.median(s0[ab])
            sh, shp = np.median((s1 - s0)[ab]), np.median((s1 - s0)[push])
            h = S["heads"]["x"]["push_test"]
            print(f"| {nm} | {v} | {S['n_train']:,} | {li} | {gap:.2f} | {sh:.2f} ({sh / gap:.2f}) | {shp:.2f} ({shp / gap:.2f}) | "
                  f"{auc(s0[pr], s0[ab]):.3f} | {auc(s1[pr], s1[ab]):.3f} | {auc(P.L1.values[pr], P.L1.values[ab]):.3f} | {np.mean(s0[ab] < t):.2f} -> {np.mean(s1[ab] < t):.2f} | "
                  f"{100 * h['dark_share']:.0f}% [{100 * h['ci'][0]:.0f}, {100 * h['ci'][1]:.0f}] |")


if __name__ == "__main__":
    main()
