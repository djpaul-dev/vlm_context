"""Gated steering: choose and freeze all settings on val (CPU). Reads the val run of steer_gated.py.

The val run has ungated configs and the scores of all scorers. A hard gate is then exact (edited answer where
the gate is open, base answer where it is closed), and a soft gate is interpolated between the saved alphas.
Each arm takes the config, scorer layer and cut-off with the highest net = fix - broken (gate_stage0.py). The
scorer layer is the one with the best AUC for present against absent X under "There is a X.".

Arms (g = gate; "dir" = push or conf):
  fixed          dir, pres or agree without a gate          fixed_learned   pres or agree without a gate
  probe_hard     dir, hard gate from the presence probe     probe_soft      the same with a soft gate
  main           the better of the two on val (a tie takes probe_hard): the arm that the decision rule uses
  dose           the main config without a gate, alpha times the mean gate value on captioned val questions
  probe_learned  pres or agree, probe hard gate
  pres_gate, agree_gate, agreemlp_gate   dir, hard gate from the learned classifiers
  cap_fixed      caption attention scaled, no gate
  cap_1pass      the same with a probe hard gate, from the layer after the push layer
  cap_2pass      the same in all layers; the gate comes from a first pass without edits
  rand1..10      random directions with the gate of main
Baselines without edits: offset, veto (probe only), combo (L and probe), as in gate_stage0.py.

Output: <W_ROOT>/<model>/steer_gated/{frozen.json,val_arms.csv}
"""
import json

import numpy as np

from gate_stage0 import best_cut, interp_alpha, logistic, masks, net_of, predict, rate
from gated_lib import CheckFailed, config, guarded, is_cap, load_run, model_dir, scorer_layer, split_cfg, write_csv
from dvk.stats import auc


def pick_scorer(V, names):
    """Scorer with the best AUC under the true and false assertion (tie: lower layer)."""
    m = V.group.isin(["false", "present"]).to_numpy()
    y = (V.group[m] == "present").astype(int)
    a = {n: float(auc(V[f"s_{n}"][m], y)) for n in names}
    best = max(names, key=lambda n: (round(a[n], 6), -scorer_layer(n)))
    return best, a[best]


def allowed(cfg, names):
    """Scorers that a gate can read for this config. A caption edit from layer 0 is a two-pass edit: any layer."""
    d, layer, _, _ = split_cfg(cfg)
    if is_cap(d):
        return [n for n in names if layer == 0 or scorer_layer(n) < layer]
    return [n for n in names if scorer_layer(n) <= layer]


def hard_arm(V, M, cfgs, names):
    yes0, tried = V.Lb.to_numpy() > 0, []
    for c in cfgs:
        n, a = pick_scorer(V, allowed(c, names))
        s, yes = V[f"s_{n}"].to_numpy(), V[c].to_numpy() > 0
        tau, net = best_cut(lambda t: np.where(s < t, yes, yes0), s, M)
        tried.append(dict(cfg=c, gate=dict(scorer=n, mode="hard", tau=tau), net_val=net, auc_val=a))
    return max(tried, key=lambda r: r["net_val"])


def soft_arm(V, M, cfgs, names):
    m, tried = V.group.isin(["false", "present"]).to_numpy(), []
    absent = (V.group[m] == "false").to_numpy(float)
    for c in cfgs:
        d, layer, alpha, _ = split_cfg(c)
        n, a = pick_scorer(V, allowed(c, names))
        s = V[f"s_{n}"].to_numpy()[:, None]
        fit = logistic(s[m], absent)
        L = interp_alpha(V, cfgs, d, layer, alpha * predict(fit, s))
        tried.append(dict(cfg=c, gate=dict(scorer=n, mode="soft", a=float(fit[0][0]), b=fit[1]), net_val=net_of(L > 0, M), auc_val=a))
    return max(tried, key=lambda r: r["net_val"])


def fixed_arm(V, M, cfgs):
    return max((dict(cfg=c, gate=None, net_val=net_of(V[c].to_numpy() > 0, M)) for c in cfgs), key=lambda r: r["net_val"])


def baselines(V, M, probes):
    m = V.group.isin(["false", "present"]).to_numpy()
    Lb = V.Lb.to_numpy()
    yes0 = Lb > 0
    c, net = best_cut(lambda t: Lb > max(t, 0.0), Lb[yes0], M)
    out = dict(offset=dict(c=max(c, 0.0), net_val=net))
    n, a = pick_scorer(V, probes)
    s = V[f"s_{n}"].to_numpy()
    tau, net = best_cut(lambda t: yes0 & (s >= t), s, M)
    out["veto"] = dict(scorer=n, tau=tau, net_val=net, auc_val=a)
    X = np.column_stack([Lb, s])
    fit = logistic(X[m], (V.group[m] == "present").to_numpy(float))
    p = predict(fit, X)
    cut, net = best_cut(lambda t: yes0 & (p >= t), p, M)
    out["combo"] = dict(scorer=n, coef=fit[0].tolist(), intercept=fit[1], cut=cut, net_val=net)
    return out


def run():
    V, cfgs, meta = load_run("val")
    M = masks(V)
    nf, nt = int(M["flip"].sum()), int(M["tp"].sum())
    print(f"[{config.MODEL_SLUG}] val: {len(V)} units, {nf} flips, {nt} correct yes answers with a true caption")
    if nf < 10 or nt < 10:
        raise CheckFailed("too few val units")
    names = [c[2:] for c in V.columns if c.startswith("s_")]
    of = lambda k: [n for n in names if n.split(":")[0] == k]  # noqa: E731
    pre = lambda *ds: [c for c in cfgs if split_cfg(c)[0] in ds]  # noqa: E731
    dirs, learned = pre("push", "conf"), pre("pres", "agree")
    caps = [c for c in cfgs if is_cap(split_cfg(c)[0])]
    arms = dict(
        fixed=fixed_arm(V, M, dirs + learned), fixed_learned=fixed_arm(V, M, learned),
        probe_hard=hard_arm(V, M, dirs, of("probe")), probe_soft=soft_arm(V, M, dirs, of("probe")),
        probe_learned=hard_arm(V, M, learned, of("probe")),
        pres_gate=hard_arm(V, M, dirs, of("pres")), agree_gate=hard_arm(V, M, dirs, of("agree")),
        agreemlp_gate=hard_arm(V, M, dirs, of("agreemlp")),
        cap_fixed=fixed_arm(V, M, caps),
        cap_1pass=hard_arm(V, M, [c for c in caps if split_cfg(c)[1] > 0], of("probe")),
        cap_2pass=hard_arm(V, M, [c for c in caps if split_cfg(c)[1] == 0], of("probe")))
    main = max(("probe_hard", "probe_soft"), key=lambda k: arms[k]["net_val"])  # max keeps the first of a tie

    gates, configs = {}, {}
    for k, a in arms.items():
        if a["gate"]:
            gates[k] = a["gate"]
        configs[k] = a["cfg"] + (f"@{k}" if a["gate"] else "")
    configs["main"] = configs[main]
    configs["main_ungated"], configs["probe_hard_ungated"] = arms[main]["cfg"], arms["probe_hard"]["cfg"]
    d, layer, alpha, _ = split_cfg(arms[main]["cfg"])
    s = V[f"s_{gates[main]['scorer']}"].to_numpy()
    g = (s < gates[main]["tau"]).astype(float) if main == "probe_hard" else predict((np.array([gates[main]["a"]]), gates[main]["b"]), s[:, None])
    mean_g = float(g[V.group.isin(["false", "present"]).to_numpy()].mean())
    configs["dose"] = f"{d}:{layer}:{alpha * mean_g:.4g}"
    ref = "randc" if d == "conf" else "rand"
    rand = {f"rand{k}": f"{ref}{k}:{layer}:{alpha:g}@{main}" for k in range(1, 11)}
    base = baselines(V, M, of("probe"))

    used = {gates[k]["scorer"] for k in gates} | {base["veto"]["scorer"]}
    fresh = {**configs, **{k: rand[k] for k in ("rand1", "rand2", "rand3")}}
    F = dict(model=meta["model"], commit=meta["commit"], n_flip_val=nf, n_true_val=nt, main_arm=main, mean_gate=mean_g,
             arms={**configs, **rand}, gates=gates, baselines=base, val={k: a["net_val"] for k, a in arms.items()},
             configs=list(dict.fromkeys({**configs, **rand}.values())), configs_fresh=list(dict.fromkeys(fresh.values())), scorers=sorted(used))
    p = model_dir() / "frozen.json"
    if p.exists() and json.load(open(p)) != F:
        raise CheckFailed(f"{p} exists with other settings. Settings are frozen: they must not change after a test run.")
    json.dump(F, open(p, "w"), indent=1)
    rows = [dict(arm=k, config=configs[k], net_val=round(a["net_val"], 4), auc_val=round(a.get("auc_val", float("nan")), 4),
                 gate=json.dumps(a["gate"]), open_flip=rate(V[f"s_{a['gate']['scorer']}"].to_numpy() < a["gate"]["tau"], M["flip"])
                 if a["gate"] and a["gate"]["mode"] == "hard" else "") for k, a in arms.items()]
    write_csv(model_dir() / "val_arms.csv", rows)
    for r in rows:
        print("  ", r)
    print(f"main arm: {main}; mean gate {mean_g:.3f}; dose {configs['dose']}")
    for k, v in base.items():
        print("  ", k, v)
    return f"{len(F['configs'])} configs frozen"


if __name__ == "__main__":
    guarded("GATE_SELECT", run)
