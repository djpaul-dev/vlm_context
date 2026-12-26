"""Gated steering: results of the frozen configs on test, fresh or pope (CPU).

    python scripts/analyze_gated.py --data test|fresh|pope

fix, broken, net and the photo bootstrap are the ones of gate_stage0.py. On POPE the clusters are images.
The decision rule uses the arm "main": useful only if its net is above both "fixed" and "offset", each with a
paired 95% CI above 0. If "veto" or "combo" is as good, the probe helps but steering is not necessary. All other comparisons are secondary and have no correction for multiple tests.

Units with a base answer of no have no edited run on fresh and count as no in all arms. On test and pope they
were run, so "made_yes" gives the wrong yes answers that an arm creates on absent X.

Output: <W_ROOT>/<model>/steer_gated/results/<data>_{summary.json,methods.csv,units.csv}
"""
import argparse
import json

import numpy as np
import pandas as pd

from gate_stage0 import SEED, SIDE, ci, evaluate, masks, net_of, photo_weights, predict, rate, show_num
from gated_lib import CheckFailed, config, guarded, load_run, model_dir

GATED = ["probe_hard", "probe_soft", "probe_learned", "pres_gate", "agree_gate", "agreemlp_gate"]
PAIRS = ([("main", b) for b in ("fixed", "offset", "veto", "combo", "dose", "main_ungated")]
         + [(a, b) for a in GATED + ["cap_fixed", "cap_1pass", "cap_2pass"] for b in ("fixed", "offset")]
         + [("cap_1pass", "cap_fixed"), ("cap_2pass", "cap_fixed"), ("agree_gate", "main"), ("agreemlp_gate", "main")])


def answers(T, F):
    """Answers (True = yes) of each arm and baseline."""
    A = {"none": T.Lb.to_numpy() > 0}
    A.update({k: T[c].to_numpy() > 0 for k, c in F["arms"].items() if not k.startswith("rand")})
    Lb, B = T.Lb.to_numpy(), F["baselines"]
    s = T[f"s_{B['veto']['scorer']}"].to_numpy()
    A["offset"] = Lb > B["offset"]["c"]
    A["veto"] = A["none"] & (s >= B["veto"]["tau"])
    A["combo"] = A["none"] & (predict((np.array(B["combo"]["coef"]), B["combo"]["intercept"]), np.column_stack([Lb, s])) >= B["combo"]["cut"])
    A["oracle"] = np.where((T.group != "present").to_numpy(), A["main_ungated"], A["none"])
    return A


def controls(T, F, A):
    """Random directions with the main gate; permuted hard gate; the gate in the pass against the saved score."""
    M = masks(T)
    rnd = {k: net_of(T[c].to_numpy() > 0, M) for k, c in F["arms"].items() if k.startswith("rand") and c in T.columns}
    h = F["gates"]["probe_hard"]
    open_ = T[f"s_{h['scorer']}"].to_numpy() < h["tau"]
    y = A["probe_hard_ungated"]
    # permute inside the units that were run: the others have no edited answer
    ran, rng, sh = np.flatnonzero(T.ran.to_numpy()), np.random.default_rng(SEED), []
    for _ in range(200):
        o = open_.copy()
        o[ran] = open_[rng.permutation(ran)]
        sh.append(net_of(np.where(o, y, A["none"]), M))
    same = (np.where(open_, y, A["none"]) == A["probe_hard"])[ran]
    return dict(random_directions=rnd, random_max=max(rnd.values()), shuffled_probe_hard=dict(mean=float(np.mean(sh)), range95=ci(np.array(sh))),
                gate_open=dict(flip=rate(open_, M["flip"]), true_yes=rate(open_, M["tp"])),
                offline_gate_agrees=float(same.mean()))


def verdict(D):
    f, o = D["main - fixed"]["ci"][0] > 0, D["main - offset"]["ci"][0] > 0
    if f and o:
        simple = [b for b in ("veto", "combo") if D[f"main - {b}"]["ci"][0] <= 0]
        note = f", but it is not shown to be better than {' and '.join(simple)}, which need no steering" if simple else ""
        return "main is above fixed steering and above the offset" + note
    if f:
        return "main repairs fixed steering, but it is not shown to be better than a threshold shift (offset)"
    return "main is not shown to be better than fixed steering" + (" (it is above the offset)" if o else "")


def run(args):
    F = json.load(open(model_dir() / "frozen.json"))
    Tall, cfgs, meta = load_run(args.data)
    if meta["gates"] != F["gates"]:
        raise CheckFailed("the run used other gates than frozen.json")
    T = Tall[~Tall.group.isin(SIDE)].reset_index(drop=True)
    A, M = answers(T, F), masks(T)
    if not M["flip"].any() or not M["tp"].any():
        raise CheckFailed("no flips or no correct yes answers in this run")
    W = photo_weights(T.lccn, args.nboot)
    rows, D = evaluate(T, A, W, pairs=PAIRS)
    ran = T.ran.to_numpy()
    for r in rows:
        m = M["false"] & ran & ~A["none"]
        r["made_yes"] = rate(A[r["method"]], m) if meta["all_units"] else float("nan")
        r["n_no_absent"] = int(m.sum())
    out = dict(model=meta["model"], data=args.data, commit=meta["commit"], attn=meta["attn"], n_units=len(T), n_photos=int(T.lccn.nunique()),
               n_push=int(((T.group == "false") & (T.L0 < 0) & (T.Lb - T.L0 >= 2)).sum()), main_arm=F["main_arm"], arms=F["arms"],
               verdict=verdict(D), methods=rows, diffs=D, controls=controls(T, F, A))
    if args.data == "test":  # the eye-checked label exclusions exist only for the original photos
        out["methods_clean"], out["diffs_clean"] = evaluate(T, A, W, clean=True, pairs=PAIRS)
        P = Tall[(Tall.group == "side_present") & (Tall.Lb > 0)]  # secondary: a caption switch removes this cost
        out["no_caption_yes_lost"] = dict(n=len(P), **{k: float((P[F["arms"][k]] <= 0).mean()) for k in ("fixed", "main", "main_ungated")})
    if args.data == "pope":
        y = (T.group == "present").to_numpy()
        out["accuracy_with_caption"] = {k: float((a == y).mean()) for k, a in A.items()}

    dst = model_dir() / "results"
    dst.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst / f"{args.data}_summary.json", "w"), indent=1)
    pd.DataFrame(rows).to_csv(dst / f"{args.data}_methods.csv", index=False)
    U = T[["uid", "lccn", "group", "label_ok", "ran", "L0", "Lb"] + [c for c in T.columns if c.startswith("s_")] + cfgs]
    U.to_csv(dst / f"{args.data}_units.csv", index=False)

    print(f"[{config.MODEL_SLUG}] {args.data}: {len(T)} units, {out['n_photos']} photos, main arm {F['main_arm']} = {F['arms']['main']}")
    print(pd.DataFrame([{k: show_num(v) for k, v in r.items()} for r in rows]).to_string(index=False))
    for k, v in D.items():
        print(f"  net {k}: {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    for k in ("controls", "no_caption_yes_lost", "accuracy_with_caption"):
        if k in out:
            print(f"{k}: {json.dumps(out[k])}")
    print("verdict:", out["verdict"])
    if out["controls"]["offline_gate_agrees"] < 0.97:
        raise CheckFailed("the gate in the forward pass does not agree with the gate from the saved scores")
    return f"{args.data}: {out['verdict']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "fresh", "pope"], required=True)
    ap.add_argument("--nboot", type=int, default=1000)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    guarded("ANALYZE_GATED", lambda: run(args))


if __name__ == "__main__":
    main()
