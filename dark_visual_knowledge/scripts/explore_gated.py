"""Gated steering: exploratory analysis of the saved results (CPU, no model, no torch).

    python scripts/explore_gated.py

Makes the numbers of GATED_STEERING.md section 7 and of "Comparison with no caption" in section 6. The analyses were
chosen after the results were seen. Input: results_data/gated_steering/ (in git), so it runs on any computer with numpy
and pandas. Definitions of flip, true yes, fix, broken and net are the ones of analyze_gated.py.

Output: results_data/gated_steering/explore/
  separation.csv       7a  AUC of the answer, the old probe and the new probe, present against absent X
  probe_rule.csv       7b  the rule "no if the new probe is below the cut-off" against fixed steering
  repairs.csv          7c  what fixed steering and blocked caption attention do to L
  no_caption.csv       6   the caption-free answer against the main arm (test only)
  suspect_labels.csv   7d  absent questions where all models say "yes" without a caption, to check by eye
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results_data" / "gated_steering"
OUT = ROOT / "explore"
MODELS = ["qwen3-vl-8b-instruct", "gemma-4-e4b-it", "qwen3-vl-4b-instruct"]
DATA = ["fresh", "test", "pope"]
N_BOOT, SEED = 1000, 0


def auc(pos, neg):
    """Chance that a positive has a higher score than a negative; ties count half."""
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    n = len(pos)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * len(neg))


def bootstrap(photo, stats):
    """stats: name -> f(row indices). Returns name -> (estimate, low, high), 95%, photos resampled.
    A draw in which a group is empty gives nan and is left out."""
    rng = np.random.default_rng(SEED)
    rows = list(pd.Series(np.arange(len(photo))).groupby(np.asarray(photo)).indices.values())
    draws = []
    for _ in range(N_BOOT):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        draws.append([f(i) for f in stats.values()])
    lo, hi = np.nanpercentile(np.array(draws), [2.5, 97.5], axis=0)
    every = np.arange(len(photo))
    return {k: (f(every), a, b) for (k, f), a, b in zip(stats.items(), lo, hi)}


def columns(name, r):
    return {name: round(r[0], 4), f"{name}_lo": round(r[1], 4), f"{name}_hi": round(r[2], 4)}


def share(x, mask):
    return x[mask].mean() if mask.any() else np.nan


def net(no, wrong, right):
    """i -> share of the wrong yes answers that become no, minus the same share of the correct yes answers."""
    return lambda i: share(no[i], wrong[i]) - share(no[i], right[i])


def read_raw(model, data, kind):
    rows = []
    for p in sorted((ROOT / model / data).glob(f"{kind}*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            rows += [json.loads(line) for line in f]
    if not rows:
        raise FileNotFoundError(f"no {kind} files in {ROOT / model / data}")
    return {r["uid"]: r for r in rows}


def groups(group, L0, Lb):
    """Masks: flip, all wrong yes answers with a false caption, correct yes answers."""
    false, yes = group == "false", Lb > 0
    return false & (L0 < 0) & (Lb - L0 >= 2) & yes, false & yes, (group == "present") & yes


def val_cut(model, scorer):
    """Cut-off of the new probe with the best net on val (the middle one, if some are equal)."""
    base, steer = read_raw(model, "val", "base"), read_raw(model, "val", "steer")
    rows = [r for r in base.values() if r["group"] in ("false", "present")]
    Lb = np.array([steer[r["uid"]]["L"]["base"] if r["uid"] in steer else r["L"] for r in rows])
    L0 = np.array([base[r["twin"]]["L"] if r["twin"] in base else np.nan for r in rows])
    s = np.array([r["s"][scorer] for r in rows])
    flip, _, right = groups(np.array([r["group"] for r in rows]), L0, Lb)
    v = np.unique(s[flip | right])
    cuts = np.concatenate([[v[0] - 1], (v[1:] + v[:-1]) / 2])
    nets = np.array([share(s <= c, flip) - share(s <= c, right) for c in cuts])
    best = np.flatnonzero(np.isclose(nets, nets.max()))
    return float(cuts[best[len(best) // 2]])


def main():
    frozen = {m: json.load(open(ROOT / m / "frozen.json")) for m in MODELS}
    cut = {m: val_cut(m, frozen[m]["gates"]["pres_gate"]["scorer"]) for m in MODELS}
    out = {k: [] for k in ("separation", "probe_rule", "repairs", "no_caption", "suspect_labels")}
    for d in DATA:
        T = {m: pd.read_csv(ROOT / m / "results" / f"{d}_units.csv").set_index("uid") for m in MODELS}
        first = T[MODELS[0]]
        for m in MODELS:
            if set(T[m].index) != set(first.index):
                raise ValueError(f"{d}: {m} has other questions than {MODELS[0]}")
            T[m] = T[m].loc[first.index]
        no_cap_yes = np.all([T[m].L0.to_numpy() >= 0 for m in MODELS], axis=0)
        suspect = no_cap_yes & (first.group == "false").to_numpy()
        out["suspect_labels"] += [dict(data=d, uid=u, photo=first.lccn[u], **{f"L0_{m}": T[m].L0[u] for m in MODELS})
                                  for u in first.index[suspect]]

        flips = []
        for m in MODELS:
            t, F = T[m], frozen[m]
            Lb, L0, photo = t.Lb.to_numpy(), t.L0.to_numpy(), t.lccn
            new = t[f"s_{F['gates']['pres_gate']['scorer']}"].to_numpy()
            old = t[f"s_{F['gates']['probe_hard']['scorer']}"].to_numpy()
            Lfix, Lmain, Lcap = (t[F["arms"][a]].to_numpy() for a in ("fixed", "main", "cap_fixed"))
            flip, wrong, right = groups(t.group.to_numpy(), L0, Lb)
            flips.append(flip)

            # 7a. "yes answers only" is selected with L, which makes L look worse than it is. Use "all".
            for name, keep in (("all", np.ones(len(t), bool)), ("yes answers only", Lb > 0)):
                P, N = (t.group == "present").to_numpy() & keep, (t.group == "false").to_numpy() & keep
                A = {k: (lambda i, x=x: auc(x[i][P[i]], x[i][N[i]])) for k, x in (("L", Lb), ("old", old), ("new", new))}
                r = bootstrap(photo, {**A, "new - L": lambda i: A["new"](i) - A["L"](i), "new - old": lambda i: A["new"](i) - A["old"](i)})
                row = dict(model=m, data=d, questions=name, n_present=int(P.sum()), n_absent=int(N.sum()))
                for k, v in r.items():
                    row.update(columns(k, v))
                out["separation"].append(row)

            # 7b
            clean, before = wrong & ~suspect, wrong & (L0 >= 0)
            rule, fixed = new <= cut[m], Lfix <= 0
            row = dict(model=m, data=d, cut=round(cut[m], 4), n_flip=int(flip.sum()), n_already_wrong=int(before.sum()),
                       n_wrong_without_suspects=int(clean.sum()), n_true_yes=int(right.sum()))
            for k, x in (("fixed", fixed), ("rule", rule)):
                row.update({f"{k}_fix": round(share(x, flip), 4), f"{k}_already_wrong": round(share(x, before), 4),
                            f"{k}_broken": round(share(x, right), 4)})
            r = bootstrap(photo, {k: (lambda i, w=w: net(rule, w, right)(i) - net(fixed, w, right)(i))
                                  for k, w in (("rule - fixed, flips", flip), ("rule - fixed, all wrong", clean))})
            for k, v in r.items():
                row.update(columns(k, v))
            out["probe_rule"].append(row)

            # 7c
            rank = lambda x: pd.Series(x[flip]).rank()  # noqa: E731
            lost = right & fixed
            out["repairs"].append(dict(
                model=m, data=d, auc_L_before=round(auc(Lb[right], Lb[flip]), 4), auc_L_fixed=round(auc(Lfix[right], Lfix[flip]), 4),
                push_corr_fixed=round(rank(Lb - Lfix).corr(rank(Lb - L0)), 4),
                push_corr_cap_fixed=round(rank(Lb - Lcap).corr(rank(Lb - L0)), 4), n_broken_by_fixed=int(lost.sum()),
                broken_in_lowest_quarter=round(share(Lb <= np.quantile(Lb[right], 0.25), lost), 4)))

            # section 6: only test has caption-free runs of the present questions ("<item>|<variant>|none")
            if d == "test":
                base = read_raw(m, "test", "base")
                free = np.array([base["|".join(u.split("|")[:2]) + "|none"]["L"] for u in t.index[flip | right]])
                no_cap = np.zeros(len(t), bool)
                no_cap[flip | right] = free <= 0
                a, b = net(no_cap, flip, right), net(Lmain <= 0, flip, right)
                row = dict(model=m, no_caption_broken=round(share(no_cap, right), 4), main_broken=round(share(Lmain <= 0, right), 4))
                for k, v in bootstrap(photo, {"no_caption_net": a, "main_net": b, "difference": lambda i: a(i) - b(i)}).items():
                    row.update(columns(k, v))
                out["no_caption"].append(row)
        n_abs = int((first.group == "false").sum())
        chance = float(np.prod([f.sum() / n_abs for f in flips]) * n_abs)
        print(f"{d}: {suspect.sum()} of {n_abs} absent questions are yes in all models without a caption; "
              f"{np.all(flips, axis=0).sum()} flip in all models ({chance:.1f} expected if independent)")

    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    for k, rows in out.items():
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{k}.csv", index=False)
        if k != "suspect_labels":
            print(f"\n{k}\n{df.to_string(index=False)}")
    print(f"\nEXPLORE_GATED OK -> {OUT}")


if __name__ == "__main__":
    main()
