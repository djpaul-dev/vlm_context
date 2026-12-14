"""Cohen's kappa for the hand-check sheet, per task, with photo-clustered bootstrap CIs.

Usage: python scripts/kappa.py handcheck/handcheck_sheet.tsv [--blind-file filled_blind.tsv]
Labellers fill human_1 / human_2 in the blind sheet; this script joins on `row` with the full sheet
(which has current_label) and reports kappa for: current vs human_1, current vs human_2,
human_1 vs human_2, plus raw agreement and n. Blank cells are skipped pairwise. Also reports a
collapsed version for 3-way tasks (e.g. absent vs not-absent) where that is the decision used.
"""
import argparse
import csv
import random
from collections import Counter

COLLAPSE = {  # the binary decision each label set feeds into the study
    "hard_absent": lambda v: "absent" if v == "absent" else "not_absent",
    "c1": lambda v: "present" if v == "present" else "not_present",
    "d1": lambda v: "yes" if v == "yes" else "not_yes",
    "inpaint": lambda v: "fail" if v in ("still_visible", "partial", "failed", "whole-frame") else "ok",
    "span_tier": lambda v: v,
}


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(pairs, n=2000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        k = kappa([x for x, _ in s], [y for _, y in s])
        if k == k:
            vals.append(k)
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (float("nan"),) * 2


def norm(v):
    return v.strip().lower().replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--blind-file", default="", help="filled blind sheet; human columns taken from here")
    a = ap.parse_args()
    rows = {r["row"]: r for r in csv.DictReader(open(a.sheet), delimiter="\t")}
    if a.blind_file:
        for r in csv.DictReader(open(a.blind_file), delimiter="\t"):
            if r["row"] in rows:
                rows[r["row"]]["human_1"], rows[r["row"]]["human_2"] = r.get("human_1", ""), r.get("human_2", "")
    print("task\tcomparison\tlabels\tn\tagreement\tkappa\t95% CI")
    for task in sorted({r["task"] for r in rows.values()}):
        rs = [r for r in rows.values() if r["task"] == task]
        for c1, c2 in (("current_label", "human_1"), ("current_label", "human_2"), ("human_1", "human_2")):
            for mode in ("full", "collapsed"):
                f = (lambda v: v) if mode == "full" else COLLAPSE[task]
                pairs = [(f(norm(r[c1])), f(norm(r[c2]))) for r in rs if r[c1].strip() and r[c2].strip()]
                if not pairs:
                    continue
                k = kappa([x for x, _ in pairs], [y for _, y in pairs])
                lo, hi = boot(pairs)
                ag = sum(x == y for x, y in pairs) / len(pairs)
                print(f"{task}\t{c1} vs {c2}\t{mode}\t{len(pairs)}\t{ag:.2f}\t{k:.2f}\t[{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
