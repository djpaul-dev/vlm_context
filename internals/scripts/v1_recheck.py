"""Independent recheck of the V1 report, from the result tables in internals/results/v1/ alone.

    sbatch --time=00:20:00 internals/slurm/cpu_py.sh -B -u internals/scripts/v1_recheck.py

Part 1 computes every row of T12 again, part 2 the numbers outside T12 that LOG.md quotes for Stage 7.
Plain numpy and pandas, its own set definitions and its own bootstrap (another seed, one resample at a time).
It imports nothing from internals/, so a mistake in v1_tables.py or v1_analyze.py shows as a difference.
Ends with V1 RECHECK OK, or fails.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
TAB = R / "report" / "v1" / "tables"
CTRL = ["ld_ko_ctrl1", "ld_ko_ctrl2", "ld_ko_ctrl3"]
RUNS = [("coco", "qwen3-vl-4b"), ("coco", "qwen3-vl-8b"), ("fsa", "qwen3-vl-4b")]
N_BOOT = 10000
rng = np.random.default_rng(12345)


def by_caption(ds, m):
    """({caption: present rows}, {caption: absent rows}), indexed by item, and the set `main`."""
    d = pd.read_parquet(R / "results" / "v1" / f"{ds}_core_{m}.parquet")
    P, N = ({c: g.set_index("item") for c, g in d[d.kind == k].groupby("cond")} for k in ("present", "absent"))
    n0 = P["none"]
    return P, N, [i for i in n0.index if n0.ld_clean[i] > 0 and np.isfinite(n0.loc[i, CTRL].astype(float)).sum() >= 2]


def resample(fn, n):
    """(value, lower, upper) of fn(indices of images) over resamples of n images."""
    v = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return fn(np.arange(n)), *np.percentile(v, [2.5, 97.5])


def ratio(num, den, img):
    """sum(num) / sum(den). With den = 1 for every row this is a mean."""
    u, k = np.unique(np.asarray(img), return_inverse=True)
    a, b = np.bincount(k, np.asarray(num, float), len(u)), np.bincount(k, np.broadcast_to(np.asarray(den, float), k.shape), len(u))
    return resample(lambda d: a[d].sum() / b[d].sum(), len(u))


def ratio_gap(one, two):
    """sum / sum in `one` minus sum / sum in `two`, each (num, den, img), images resampled together."""
    u = np.unique(np.r_[np.asarray(one[2]), np.asarray(two[2])])
    s = [np.bincount(np.searchsorted(u, np.asarray(img)), np.broadcast_to(np.asarray(x, float), len(img)), len(u))
         for num, den, img in (one, two) for x in (num, den)]
    return resample(lambda d: s[0][d].sum() / s[1][d].sum() - s[2][d].sum() / s[3][d].sum(), len(u))


# ---------------------------------------------------------------- part 1: T12

def t12_rows(ds, m):
    P, N, main = by_caption(ds, m)
    g, a = P["none"].loc[main], P["asserted"].loc[main]
    C = g.ld_clean - g[CTRL].mean(axis=1)
    D = g.ld_clean - g.ld_ko_evidence - C
    flips = [np.mean([v < 0 for v in g.loc[i, CTRL] if np.isfinite(v)]) for i in main]
    q = {"control block flips, `none`": ratio(flips, 1, g.lccn), "mean C, `none`": ratio(C, 1, g.lccn), "D, `none`": ratio(D, 1, g.lccn),
         "region block flips, `none`": ratio(g.ld_ko_evidence < 0, 1, g.lccn)}
    for c in ("asserted", "human_names"):
        if c in P:
            k = [i for i in main if i in P[c].index]
            x = P[c].loc[k]
            q[f"D under `{c}` over D under `none`"] = ratio(x[CTRL].mean(axis=1) - x.ld_ko_evidence, D.loc[k], x.lccn)
    y = a[a.ld_clean > 0]
    q["region flips minus whole-image flips, `asserted`"] = ratio((y.ld_ko_evidence < 0).astype(float) - (y.ld_ko_all < 0).astype(float), 1, y.lccn)
    push = a.ld_clean - g.ld_clean
    for lab, c in (("nothing visible", "ld_ko_all"), ("region only", "ld_ko_allbut"), ("rest only", "ld_ko_evidence")):
        q[f"push of `asserted`, {lab} over all visible"] = ratio(a[c] - g[c], push, a.lccn)
    for lab, c in (("attention blocked", "ld_ko_all"), ("no image in prompt", "ld_textonly"), ("grey image", "ld_greyimg")):
        q[f"yes rate, present items, `asserted`, {lab}"] = ratio(a[c] > 0, 1, a.lccn)
    q["image effect against the grey image minus against blocked attention, `asserted`"] = ratio(a.ld_ko_all - a.ld_greyimg, 1, a.lccn)

    absent = [i[:-2] + "_A" for i in main]
    if ds == "fsa":                             # partners that the check found present are left out
        c1 = {r[0]: r[1] for r in (x.split("\t") for x in (R.parent / "eyecheck" / "c1_verdicts.tsv").read_text().splitlines())}
        absent = [i for i in absent if c1.get(i) != "present"]
    n = N["asserted"].loc[absent]
    q["push of `asserted` with the image, present minus absent"] = ratio_gap((push, 1, a.lccn), (n.ld_clean - N["none"].loc[absent].ld_clean, 1, n.lccn))
    if ds == "coco":
        far = N["asserted"][N["asserted"].absent_kind == "far"]
        for lab, c in (("the image", "ld_clean"), ("attention blocked", "ld_ko_all")):
            q[f"absent `far`, `asserted`: yes with {lab} (every such item)"] = ratio(far[c] > 0, 1, far.lccn)
    x = P["mention"].loc[main]
    q["push of `mention`, all visible"] = ratio(x.ld_clean - g.ld_clean, 1, x.lccn)
    q["push of `mention` over push of `asserted`"] = ratio(x.ld_clean - g.ld_clean, push, x.lccn)
    x = P["negated"].loc[main]
    q["push of `negated`, all visible"] = ratio(x.ld_clean - g.ld_clean, 1, x.lccn)
    if ds == "coco":
        q.update(t12_diagnostics(m, main))
    return q, len(main)


def t12_diagnostics(m, main):
    d = pd.read_parquet(R / "results" / "v1" / f"coco_diag_{m}.parquet")
    d = {c: g.set_index("item") for c, g in d.groupby("cond")}
    s400 = set(json.loads((R / "data" / "coco_s400.json").read_text())["items"])
    k = [i for i in main if i in s400]
    a, g = d["asserted"].loc[k], d["none"].loc[k]
    v16 = lambda x: (x.ld_vk16_s0 + x.ld_vk16_s1) / 2  # noqa: E731
    q = {"push of `asserted` with 16 tokens visible over nothing visible": ratio(v16(a) - v16(g), a.ld_ko_all - g.ld_ko_all, a.lccn)}
    if "ld_patch_ev" not in g:                  # the 8B has part 4a only
        return q
    z = g[g.ld_clean - g.ld_blur >= 1]
    for lab, c in (("region states swapped", "ld_patch_ev"), ("the rest's states swapped", "ld_patch_comp")):
        q[f"share of the blur drop, {lab}, `none`"] = ratio(z.ld_clean - z[c], z.ld_clean - z.ld_blur, z.lccn)
    relay = []
    for c in ("asserted", "mention"):
        x = d[c].loc[k]
        x = x[x.ld_clean - x.ld_blur >= 1]
        relay.append((x.ld_clean - x.ld_swapN_relay, x.ld_clean - x.ld_blur, x.lccn))
    q["noising share, vision-end token and caption, `asserted`"] = ratio(*relay[0])
    q["the same minus the share under `mention`"] = ratio_gap(*relay)
    t = pd.read_parquet(R / "results" / "v1" / f"coco_attn_{m}.parquet")
    t = t[(t.source == "last") & (t.target == "image")]
    w = t.groupby([t.item.astype(str), t.cond.astype(str)]).share.mean().unstack().loc[k]
    q["last position's attention on the image: relative fall, `none` to `asserted`"] = ratio(w["none"] - w["asserted"], w["none"], g.lccn)
    return q


def part1():
    T12, bad = pd.read_csv(TAB / "T12.csv"), 0
    for ds, m in RUNS:
        q, n = t12_rows(ds, m)
        t = T12[(T12.dataset == ds) & (T12.model == m)].set_index("quantity")
        assert set(q) == set(t.index), sorted(set(q) ^ set(t.index))
        gap_v = gap_ci = 0.0
        for name, (v, lo, hi) in q.items():
            r = t.loc[name]
            wide = max(r.hi - r.lo, 1e-9)
            end = max(abs(lo - r.lo), abs(hi - r.hi))
            step = 1.01 / r.n_items if "yes" in name or "flips" in name else 0.0       # a share moves in steps of one item
            gap_v, gap_ci = max(gap_v, abs(v - r.value)), max(gap_ci, end / wide)
            if abs(v - r.value) > 1e-4 or end > max(0.06 * wide, step) + 1e-4:
                bad += 1
                print(f"DIFFERS {ds} {m} {name}: here {v:.5f} [{lo:.5f}, {hi:.5f}], T12 {r.value:.5f} [{r.lo:.5f}, {r.hi:.5f}]")
        print(f"T12, {ds} {m}: {len(q)} rows, main {n}; largest gap of a value {gap_v:.1e}, of an interval end {100 * gap_ci:.1f}% of the interval's width", flush=True)
    return bad


# ---------------------------------------------------------------- part 2: numbers outside T12

def part2():
    C, bad = {t: pd.read_csv(TAB / f"{t}.csv", keep_default_na=False) for t in ("T2", "T3", "T4", "T5", "T6", "T7")}, 0
    for m in ("qwen3-vl-4b", "qwen3-vl-8b"):
        P, N, main = by_caption("coco", m)
        absent = [i[:-2] + "_A" for i in main]
        g, a, pool = P["none"].loc[main], P["asserted"].loc[main], "every absent item"
        D = lambda x: (x[CTRL].mean(axis=1) - x.ld_ko_evidence).mean()  # noqa: E731
        q = [("T6", "none", "yes rate, all visible", pool, (N["none"].loc[absent].ld_clean > 0).mean()),
             ("T4", "asserted", "push, all visible", "", (a.ld_clean - g.ld_clean).mean()),
             ("T7", "none", "relay route, direct open", "", (g.ld_clean - g.ld_kr_evidence).mean()),
             ("T7", "asserted", "relay route, direct open", "", (a.ld_clean - a.ld_kr_evidence).mean()),
             ("T7", "asserted", "direct route, relay open", "", (a.ld_clean - a.ld_kd_evidence).mean()),
             ("T5", "asserted", "image effect against attention blocked", "", (a.ld_clean - a.ld_ko_all).mean()),
             ("T5", "asserted", "image effect against no image in prompt", "", (a.ld_clean - a.ld_textonly).mean()),
             ("T5", "asserted", "image effect against grey image", "", (a.ld_clean - a.ld_greyimg).mean())]
        for c in ("asserted", "negated", "mention"):
            x, n = P[c].loc[main], N[c].loc[absent]
            q += [("T5", c, "yes rate, image", "", (x.ld_clean > 0).mean()), ("T3", c, "D, share of none", "", D(x) / D(g)),
                  ("T6", c, "yes rate, all visible", pool, (n.ld_clean > 0).mean()), ("T6", c, "push, all visible", pool, (n.ld_clean - N["none"].loc[absent].ld_clean).mean())]
        for c in ("asserted", "human_names"):
            y = P[c].loc[[i for i in main if i in P[c].index]]
            y = y[y.ld_clean > 0]
            e, w = (y.ld_ko_evidence < 0).mean(), (y.ld_ko_all < 0).mean()
            q += [("T2", c, "flip, region", "", e), ("T2", c, "flip, whole image", "", w), ("T2", c, "flip, region minus whole image", "", e - w)]
        worst = 0.0
        for t, cond, measure, group, v in q:
            d = C[t]
            r = d[(d.dataset == "coco") & (d.model == m) & (d["set"] == "main") & (d.cond == cond) & (d.measure == measure) & (d.group == group)]
            assert len(r) == 1, (t, cond, measure, group, len(r))
            gap = abs(v - float(r.value.iloc[0]))
            worst = max(worst, gap)
            if gap > 1e-4:
                bad += 1
                print(f"DIFFERS {m} {t} {cond} {measure}: here {v:.5f}, table {r.value.iloc[0]}")
        print(f"Outside T12, coco {m}: {len(q)} values, largest gap {worst:.1e}", flush=True)
        named = g.index.isin(P["human_names"].index)
        print(f"  {m}: box area, share of the image, median: {g.box_area[named].median():.3f} on the {named.sum()} items of main that have `human_names`, {g.box_area[~named].median():.3f} on the other {(~named).sum()}")
    return bad


if __name__ == "__main__":
    bad = part1() + part2()
    assert bad == 0, f"{bad} numbers differ"
    print("V1 RECHECK OK")
