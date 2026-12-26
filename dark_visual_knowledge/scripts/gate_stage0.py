"""Gated steering, stage 0 (CPU, no model): is a probe gate better than fixed steering or a threshold shift?

Uses saved outputs only: readout/item_calls.csv (probe scores) and steer/{val,val2,test}/ (steered L).
The rules are in GATED_STEERING.md. They were written before this script was run on real data.

Why no GPU is necessary. The gate g is one number per question, read from the X tokens at a layer that is
not after the steering layer, so steering cannot change it. For one question, gated steering is thus fixed
steering with strength alpha * g:
  hard gate (g = 0 or 1)  L_gated = L_steered if the gate is open, else L_base. This is exact.
  soft gate (0 < g < 1)   L_gated is interpolated between the saved alphas. This is an approximation.

Methods. All settings are chosen on val by net = fix - broken, then frozen for test:
  fixed      steer every captioned question
  hard_gate  steer if probe score s < tau
  soft_gate  steer with alpha * P(X absent | s), P from a logistic fit on captioned val questions
  offset     no steering: answer yes only if L_base > c
  veto       no steering: a yes becomes no if s < tau (any probe layer)
  combo      no steering: a yes becomes no if a logistic model on (L_base, s) is below a cut-off
  oracle     hard gate with the true label (upper limit for the gate at the hard_gate config)
  shuffled   hard gate with s permuted between questions
  random     hard gate with the saved random directions

Metrics (captioned questions):
  fix     flip set (L0 < 0, L_base - L0 >= 2, L_base > 0; X absent, caption "There is a X.") answered no
  broken  X present + "There is a X.", L_base > 0, answered no after the repair
  broken_old  the same, but with the natural_named questions (X absent) counted as present, as in
              analyze_steer.py and paper Table 4
  natural_yes  natural_named questions (X absent, the full caption names X) answered yes

Output: <W_ROOT>/<model>/steer_gated/stage0/{summary.json,methods.csv,curves.csv,units.csv}
Run:    sbatch --export=ALL,VLMCTX_MODEL=<hf id> slurm/cpu_py.sh scripts/gate_stage0.py
The last line of the log is "GATE_STAGE0 OK ..." or "GATE_STAGE0 FAILED ...".
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, W_ROOT, config  # noqa: E402
from dvk.stats import auc  # noqa: E402

SEED = 0
FALSE, PRESENT, NATURAL = "false", "present", "natural"
SIDE = {"side_present", "side_absent"}
# Fixed-steering test results of analyze_steer.py: config -> (n_flip, fix, broken_old).
# Source: logs/dvk-an-{14458254,14467144,14467925,14484378}.out. The script must reproduce them first.
KNOWN = {
    "qwen3-vl-4b-instruct": {"push:21:2": (45, 0.622, 0.120), "conf:15:16": (45, 0.867, 0.271)},
    "qwen3-vl-8b-instruct": {"push:18:2": (40, 0.875, 0.118), "conf:15:16": (40, 0.725, 0.140)},
    "gemma-4-e4b-it": {"push:21:2": (67, 0.881, 0.147), "conf:18:16": (67, 0.612, 0.044)},
    "internvl3-8b-hf": {"push:15:2": (33, 0.758, 0.062), "conf:15:16": (33, 0.848, 0.163)},
}


class CheckFailed(Exception):
    """An input is missing, or a check on the inputs did not pass."""


def parse_cfg(cfg):
    d, layer, alpha = cfg.split(":")
    return d, int(layer), float(alpha)


# ---------- inputs ----------
def find_calls(slug):
    """Qwen extractions are in OUT_ROOT; E4B and InternVL extractions are in W_ROOT (LOG.md, 2026-12-16)."""
    tried = [r / slug / "main" / "readout" / "item_calls.csv" for r in (OUT_ROOT, W_ROOT)]
    for p in tried:
        if p.exists():
            return p
    raise CheckFailed("item_calls.csv not found. Tried: " + ", ".join(map(str, tried)))


def load_calls(path):
    """Returns (captioned rows by uid, caption-free rows by uid, X-token layers). Probe scores are named s_<layer>."""
    keep = {"uid", "u0", "source", "variant", "cond", "split", "L0", "L1", "d1", "c1"}
    C = pd.read_csv(path, usecols=lambda c: c in keep or re.fullmatch(r"s[01]_x_\d+", c) is not None, low_memory=False)
    layers = sorted(int(c.rsplit("_", 1)[1]) for c in C.columns if c.startswith("s1_x_"))
    if not layers:
        raise CheckFailed(f"no X-token probe scores in {path}")
    cap = C.drop_duplicates("uid").set_index("uid").rename(columns={f"s1_x_{l}": f"s_{l}" for l in layers})
    free = C.drop_duplicates("u0").set_index("u0").rename(columns={f"s0_x_{l}": f"s_{l}" for l in layers})
    return cap, free[["L0"] + [f"s_{l}" for l in layers]], layers


def load_steer(slug, names):
    """Merge steer.py runs on the same units. Returns uid -> dict(kind, source, split, lccn, L)."""
    units = {}
    for nm in names:
        files = sorted((W_ROOT / slug / "steer" / nm).glob("steer*.jsonl"))
        if not files:
            raise CheckFailed(f"no steer*.jsonl in {W_ROOT / slug / 'steer' / nm}")
        for p in files:
            for line in open(p):
                if not line.strip():
                    continue
                r = json.loads(line)
                u = units.setdefault(r["uid"], dict(kind=r["kind"], source=r["source"], split=r["split"],
                                                    lccn=r["item"].split("_")[0], L={}))
                # the first run wins, as each run has its own "base" and the later rows are extra configs
                u["L"] = {**r["L"], **u["L"]}
    return units


def group_of(u):
    if u["kind"] == "true":
        return NATURAL if u["source"] == "natural_named" else PRESENT
    return u["kind"]  # false, side_present, side_absent


def make_table(units, cap, free, layers, split):
    """One row per unit: group, Lb (base), L0, s_<layer>, label_ok, and one column per steering config."""
    cfgs = sorted(set.intersection(*(set(u["L"]) for u in units.values())) - {"base"})
    dropped = set().union(*(set(u["L"]) for u in units.values())) - set(cfgs) - {"base"}
    if dropped:
        print(f"WARNING {split}: {len(dropped)} configs are not complete for all units and are left out: {sorted(dropped)[:5]}")
    rows, missing = [], []
    for uid, u in units.items():
        if u["split"] != split:
            raise CheckFailed(f"{uid} is in split {u['split']}, expected {split}")
        side = u["kind"] in SIDE
        src = free if side else cap
        if uid not in src.index:
            missing.append(uid)
            continue
        c = src.loc[uid]
        ok = True
        if u["kind"] == "false":  # same label exclusions as analyze_darklost.py
            ok = not ((u["source"] == "erased" and c["d1"] == "yes")
                      or (u["source"] == "constructed" and c["c1"] in ("present", "ambiguous")))
        rows.append(dict(uid=uid, lccn=u["lccn"], group=group_of(u), label_ok=ok, L0=c["L0"], Lb=u["L"]["base"],
                         Lx=c["L0"] if side else c["L1"], **{f"s_{l}": c[f"s_{l}"] for l in layers},
                         **{k: u["L"][k] for k in cfgs}))
    if len(missing) > 0.01 * len(units):
        raise CheckFailed(f"{split}: {len(missing)} of {len(units)} steered units have no probe score, e.g. {missing[:3]}")
    if missing:
        print(f"WARNING {split}: {len(missing)} units have no probe score and are left out: {missing}")
    T = pd.DataFrame(rows).sort_values("uid").reset_index(drop=True)
    num = T[["L0", "Lb", "Lx"] + [f"s_{l}" for l in layers] + cfgs].to_numpy(float)
    if not np.isfinite(num).all():
        raise CheckFailed(f"{split}: NaN or infinite scores in {int((~np.isfinite(num)).any(1).sum())} units")
    return T, cfgs


# ---------- metrics ----------
def masks(T, clean=False):
    g, Lb, L0 = T.group.to_numpy(), T.Lb.to_numpy(), T.L0.to_numpy()
    flip = (g == FALSE) & (L0 < 0) & (Lb - L0 >= 2) & (Lb > 0)
    if clean:
        flip = flip & T.label_ok.to_numpy()
    present, natural = g == PRESENT, g == NATURAL
    return dict(flip=flip, tp=present & (Lb > 0), tp_old=(present | natural) & (Lb > 0), natural=natural, false=g == FALSE)


def rate(x, m):
    return float(x[m].mean()) if m.any() else float("nan")


def net_of(yes, M):
    return rate(~yes, M["flip"]) - rate(~yes, M["tp"])


def best_cut(yes_at, values, M):
    """Cut-off with the highest net on the given units. yes_at(cut) -> bool answers. Candidates are the
    midpoints between values and the two ends; a tie takes the middle of the first tied run."""
    v = np.unique(values)
    cuts = np.concatenate([[v[0] - 1.0], (v[1:] + v[:-1]) / 2, [v[-1] + 1.0]])
    nets = np.array([net_of(yes_at(c), M) for c in cuts])
    tied = nets >= nets.max() - 1e-12
    i = int(np.argmax(tied))
    j = i
    while j + 1 < len(cuts) and tied[j + 1]:
        j += 1
    return float(cuts[(i + j) // 2]), float(nets.max())


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -30, 30)))


def predict(model, X):
    coef, intercept = model
    return sigmoid(X @ coef + intercept)


def logistic(X, y, lam=1e-3, iters=100):
    """Logistic regression with Newton steps on standardized columns. Returns (coef, intercept) for raw X."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, w = np.column_stack([(X - mu) / sd, np.ones(len(X))]), np.zeros(X.shape[1] + 1)
    R = lam * len(y) * np.diag([1.0] * X.shape[1] + [0.0])  # the intercept has no penalty
    for _ in range(iters):
        p = sigmoid(Z @ w)
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(w)), Z.T @ (p - y) + R @ w)
        w = w - step
        if np.abs(step).max() < 1e-8:
            return w[:-1] / sd, float(w[-1] - (w[:-1] * mu / sd).sum())
    raise CheckFailed("the logistic fit did not converge")


def interp_alpha(T, cfgs, d, layer, strength):
    """L of each unit at its own strength, linear between the saved alphas of (d, layer); alpha 0 is Lb."""
    al = sorted(parse_cfg(c)[2] for c in cfgs if parse_cfg(c)[:2] == (d, layer))
    grid = np.array([0.0] + al)
    Y = np.column_stack([T.Lb] + [T[f"{d}:{layer}:{a:g}"] for a in al])
    if strength.max() > grid[-1] + 1e-9:
        raise CheckFailed(f"strength {strength.max()} is above the saved alphas of {d}:{layer}")
    return np.array([np.interp(a, grid, y) for a, y in zip(strength, Y)])


# ---------- selection on val ----------
def pick_layer(T, layers):
    """Probe layer with the best AUC for present against absent X under the same caption (tie: lower layer)."""
    m = T.group.isin([FALSE, PRESENT]).to_numpy()
    y = (T.group[m] == PRESENT).astype(int)
    a = {l: auc(T[f"s_{l}"][m], y) for l in layers}
    return max(layers, key=lambda l: (round(a[l], 6), -l)), a


def select(V, cfgs, layers):
    """Choose the settings of each method on val only."""
    M = masks(V)
    if M["flip"].sum() < 10 or M["tp"].sum() < 10:
        raise CheckFailed(f"val is too small: {M['flip'].sum()} flips, {M['tp'].sum()} correct yes answers")
    yes0 = V.Lb.to_numpy() > 0
    capm = V.group.isin([FALSE, PRESENT]).to_numpy()
    absent = (V.group[capm] == FALSE).to_numpy(float)
    order = sorted(cfgs, key=lambda c: (parse_cfg(c)[0], parse_cfg(c)[1], parse_cfg(c)[2]))  # tie: lower alpha
    S, hard, soft = {}, [], []
    fx = max(order, key=lambda c: net_of(V[c].to_numpy() > 0, M))
    S["fixed"] = dict(cfg=fx, net_val=net_of(V[fx].to_numpy() > 0, M))
    for c in order:
        d, layer, alpha = parse_cfg(c)
        gl, a = pick_layer(V, [l for l in layers if l <= layer])
        s, yc = V[f"s_{gl}"].to_numpy(), V[c].to_numpy() > 0
        tau, net = best_cut(lambda t: np.where(s < t, yc, yes0), s, M)
        hard.append(dict(cfg=c, gate_layer=gl, gate_auc_val=a[gl], tau=tau, net_val=net))
        p = logistic(s[capm, None], absent)
        Ls = interp_alpha(V, cfgs, d, layer, alpha * predict(p, s[:, None]))
        soft.append(dict(cfg=c, gate_layer=gl, net_val=net_of(Ls > 0, M)))
    S["hard_gate"] = max(hard, key=lambda r: r["net_val"])
    S["soft_gate"] = max(soft, key=lambda r: r["net_val"])
    Lb = V.Lb.to_numpy()
    c, net = best_cut(lambda t: Lb > max(t, 0.0), Lb[Lb > 0], M)
    S["offset"] = dict(c=max(c, 0.0), net_val=net)
    vl, a = pick_layer(V, layers)
    s = V[f"s_{vl}"].to_numpy()
    tau, net = best_cut(lambda t: yes0 & (s >= t), s, M)
    S["veto"] = dict(layer=vl, auc_val=a[vl], tau=tau, net_val=net)
    P = logistic(np.column_stack([Lb, s])[capm], 1 - absent)
    p = predict(P, np.column_stack([Lb, s]))
    cut, net = best_cut(lambda t: yes0 & (p >= t), p, M)
    S["combo"] = dict(layer=vl, cut=cut, net_val=net)
    models = dict(combo=P, soft=logistic(V[f"s_{S['soft_gate']['gate_layer']}"].to_numpy()[capm, None], absent))
    return S, models


def answers(T, S, models, cfgs):
    """Answers (True = yes) of each frozen method."""
    yes0, Lb = T.Lb.to_numpy() > 0, T.Lb.to_numpy()
    h, so = S["hard_gate"], S["soft_gate"]
    yh = T[h["cfg"]].to_numpy() > 0
    open_ = T[f"s_{h['gate_layer']}"].to_numpy() < h["tau"]
    d, layer, alpha = parse_cfg(so["cfg"])
    g = predict(models["soft"], T[f"s_{so['gate_layer']}"].to_numpy()[:, None])
    s = T[f"s_{S['veto']['layer']}"].to_numpy()
    return {
        "none": yes0,
        "fixed": T[S["fixed"]["cfg"]].to_numpy() > 0,
        "fixed_at_gate_cfg": yh,
        "hard_gate": np.where(open_, yh, yes0),
        "soft_gate": interp_alpha(T, cfgs, d, layer, alpha * g) > 0,
        "offset": Lb > S["offset"]["c"],
        "veto": yes0 & (s >= S["veto"]["tau"]),
        "combo": yes0 & (predict(models["combo"], np.column_stack([Lb, s])) >= S["combo"]["cut"]),
        "oracle": np.where((T.group != PRESENT).to_numpy(), yh, yes0),
    }


# ---------- bootstrap ----------
def photo_weights(lccn, n, seed=SEED):
    """(n, n_units) weights: how often the photo of each unit is drawn in each resample."""
    ph, idx = np.unique(np.asarray(lccn), return_inverse=True)
    return np.random.default_rng(seed).multinomial(len(ph), np.full(len(ph), 1 / len(ph)), size=n)[:, idx].astype(float)


def boot_net(yes, M, W):
    def wrate(m):
        den = W[:, m].sum(1)
        return np.where(den > 0, W[:, m] @ (~yes[m]).astype(float) / np.maximum(den, 1e-9), np.nan)
    f, b = wrate(M["flip"]), wrate(M["tp"])
    return f, b, f - b


def ci(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


PAIRS = [(a, b) for a in ("hard_gate", "soft_gate") for b in ("fixed", "offset", "veto", "combo")]


def evaluate(T, A, W, clean=False, pairs=PAIRS):
    """Method table and paired net differences for `pairs`. T has captioned units only."""
    M = masks(T, clean)
    B = {k: boot_net(y, M, W) for k, y in A.items()}
    rows = []
    for k, y in A.items():
        f, b, n = B[k]
        rows.append(dict(method=k, n_flip=int(M["flip"].sum()), n_true_yes=int(M["tp"].sum()),
                         fix=rate(~y, M["flip"]), fix_ci=ci(f), broken=rate(~y, M["tp"]), broken_ci=ci(b),
                         net=net_of(y, M), net_ci=ci(n), broken_old=rate(~y, M["tp_old"]),
                         false_yes=rate(y, M["false"]), natural_yes=rate(y, M["natural"]), n_natural=int(M["natural"].sum())))
    D = {f"{a} - {b}": dict(diff=net_of(A[a], M) - net_of(A[b], M), ci=ci(B[a][2] - B[b][2])) for a, b in pairs}
    return rows, D


def verdict(D, gate):
    lo = {b: D[f"{gate} - {b}"]["ci"][0] for b in ("fixed", "offset")}
    if lo["fixed"] > 0 and lo["offset"] > 0:
        return "beats fixed steering and the offset"
    if lo["fixed"] > 0:
        return "beats fixed steering only"
    if lo["offset"] > 0:
        return "beats the offset only"
    return "beats neither (95% CI includes 0, or is below 0)"


# ---------- extra tables ----------
def curves(T, S, cfgs):
    """Fix against broken on test over the full range of each method's one free setting (descriptive)."""
    M, yes0, Lb, rows = masks(T), T.Lb.to_numpy() > 0, T.Lb.to_numpy(), []

    def add(method, setting, yes):
        rows.append(dict(method=method, setting=setting, fix=rate(~yes, M["flip"]), broken=rate(~yes, M["tp"])))
    for c in cfgs:
        if parse_cfg(c)[0] in ("push", "conf"):
            add("fixed " + c.rsplit(":", 1)[0], parse_cfg(c)[2], T[c].to_numpy() > 0)
    h, v = S["hard_gate"], S["veto"]
    sh, sv = T[f"s_{h['gate_layer']}"].to_numpy(), T[f"s_{v['layer']}"].to_numpy()
    yh = T[h["cfg"]].to_numpy() > 0
    qs = np.linspace(0, 1, 101)
    for t in np.unique(np.quantile(sh, qs)):
        add("hard_gate " + h["cfg"], t, np.where(sh < t, yh, yes0))
    for t in np.unique(np.quantile(sv, qs)):
        add("veto", t, yes0 & (sv >= t))
    for t in np.unique(np.quantile(Lb[yes0], qs)):
        add("offset", t, Lb > t)
    return pd.DataFrame(rows)


def separation(T, S, models, W):
    """AUC between the flip set and the correct yes answers: the two sets that a repair must tell apart."""
    M = masks(T)
    m = M["flip"] | M["tp"]
    y, Lb = M["tp"][m].astype(int), T.Lb.to_numpy()
    s = T[f"s_{S['veto']['layer']}"].to_numpy()
    scores = {"L": Lb, "probe": s, "probe_at_gate_layer": T[f"s_{S['hard_gate']['gate_layer']}"].to_numpy(),
              "combo": predict(models["combo"], np.column_stack([Lb, s]))}
    out = {}
    for k, v in scores.items():
        x = v[m]
        reps = [np.repeat(np.arange(m.sum()), w.astype(int)) for w in W[:, m]]
        bs = np.array([auc(x[r], y[r]) for r in reps])
        out[k] = dict(auc=float(auc(x, y)), ci=ci(bs))
    return out


def controls(T, S, cfgs, n_perm=200):
    """Hard gate with permuted probe scores, and with the saved random directions."""
    M, h, yes0 = masks(T), S["hard_gate"], T.Lb.to_numpy() > 0
    yh, open_ = T[h["cfg"]].to_numpy() > 0, T[f"s_{h['gate_layer']}"].to_numpy() < h["tau"]
    rng = np.random.default_rng(SEED)
    sh = [net_of(np.where(rng.permutation(open_), yh, yes0), M) for _ in range(n_perm)]
    d, layer, alpha = parse_cfg(h["cfg"])
    pat = re.compile(rf"{'rand' if d == 'push' else 'randc'}\d+:{layer}:{alpha:g}")
    rnd = {c: net_of(np.where(open_, T[c].to_numpy() > 0, yes0), M) for c in cfgs if pat.fullmatch(c)}
    return dict(gate_open=dict(flip=rate(open_, M["flip"]), true_yes=rate(open_, M["tp"])),
                shuffled=dict(mean_net=float(np.mean(sh)), range95=ci(np.array(sh))),
                random_directions=rnd or "not saved for this config (needs a GPU run)")


def no_caption(T, S):
    """Yes answers lost on present X without a caption, if the repair is also used there (secondary)."""
    P = T[(T.group == "side_present") & (T.Lb > 0)]
    h = S["hard_gate"]
    if len(P) == 0:
        return dict(n=0)
    lost = (P[h["cfg"]] <= 0).to_numpy()
    open_ = (P[f"s_{h['gate_layer']}"] < h["tau"]).to_numpy()
    return dict(n=len(P), fixed=float((P[S["fixed"]["cfg"]] <= 0).mean()), fixed_at_gate_cfg=float(lost.mean()),
                hard_gate=float((lost & open_).mean()))


# ---------- main ----------
def check_known(T, slug):
    """Reproduce the published fixed-steering numbers. A mismatch means that the inputs are not the same files."""
    M = masks(T)
    for c, (n, fix, broken) in KNOWN[slug].items():
        y = T[c].to_numpy() > 0
        got = (int(M["flip"].sum()), rate(~y, M["flip"]), rate(~y, M["tp_old"]))
        print(f"check {c}: n_flip {got[0]} (known {n}), fix {got[1]:.3f} ({fix}), broken_old {got[2]:.3f} ({broken})")
        if got[0] != n or abs(got[1] - fix) > 0.0015 or abs(got[2] - broken) > 0.0015:
            raise CheckFailed(f"{c} does not reproduce the known test result")


def git_commit():
    r = subprocess.run(["git", "-C", str(DVK), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown: " + r.stderr.strip()


def show_num(x):
    if isinstance(x, list):
        return f"[{x[0]:.2f}, {x[1]:.2f}]"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def run(args):
    slug = config.MODEL_SLUG
    if slug not in KNOWN:
        raise CheckFailed(f"{slug} is not supported. Models: {sorted(KNOWN)}. Gemma-4-12B is left out on purpose: its "
                          "saved caption-free scores (SDPA) and steered scores (eager) are from different attention modes.")
    path = find_calls(slug)
    cap, free, layers = load_calls(path)
    val_names = ["val"] + (["val2"] if (W_ROOT / slug / "steer" / "val2").exists() else [])
    print(f"[{slug}] probe scores: {path}; X layers {layers[0]}..{layers[-1]}; val runs {val_names}")
    V, vc = make_table(load_steer(slug, val_names), cap, free, layers, "val")
    Tall, tc = make_table(load_steer(slug, ["test"]), cap, free, layers, "test")
    if set(V.lccn) & set(Tall.lccn):
        raise CheckFailed("val and test share photos")
    for nm, D in (("val", V), ("test", Tall)):
        d = (D.Lb - D.Lx).abs()
        print(f"check {nm}: steer base against extraction L, median |diff| {d.median():.3f}, max {d.max():.3f}, "
              f"sign changes {int(((D.Lb > 0) != (D.Lx > 0)).sum())} of {len(D)}")
        if d.median() > 0.5:
            raise CheckFailed(f"{nm}: the steering runs and the probe scores do not come from the same inputs")
        print(f"  groups {nm}: {D.group.value_counts().to_dict()}")
    check_known(Tall, slug)

    # only configs that were saved for both splits can be chosen on val and then tested
    both = [c for c in vc if c in tc and parse_cfg(c)[0] in ("push", "conf")]
    print("candidate configs:", both)
    if not both:
        raise CheckFailed("val and test have no steering config in common")
    S, models = select(V, both, layers)
    T = Tall[~Tall.group.isin(SIDE)].reset_index(drop=True)
    A = answers(T, S, models, tc)
    W = photo_weights(T.lccn, args.nboot)
    rows, D = evaluate(T, A, W)
    rows_clean, D_clean = evaluate(T, A, W, clean=True)
    fixed_broken = next(r["broken"] for r in rows if r["method"] == "fixed")
    out = dict(
        model=config.MODEL_ID, commit=git_commit(), seed=SEED, nboot=args.nboot, item_calls=str(path), val_runs=val_names,
        numpy=np.__version__, pandas=pd.__version__, candidates=both, selected=S,
        test=rows, test_diffs=D, test_clean_labels=rows_clean, test_clean_diffs=D_clean,
        max_gain_of_a_gate_at_fixed_cfg=fixed_broken, separation=separation(T, S, models, W),
        controls=controls(T, S, tc), no_caption_yes_lost=no_caption(Tall, S),
        verdict={g: verdict(D, g) for g in ("hard_gate", "soft_gate")})

    dst = W_ROOT / slug / "steer_gated" / "stage0"
    dst.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst / "summary.json", "w"), indent=1)
    pd.concat([pd.DataFrame(rows).assign(labels="all"), pd.DataFrame(rows_clean).assign(labels="clean")]).to_csv(dst / "methods.csv", index=False)
    curves(T, S, tc).to_csv(dst / "curves.csv", index=False)
    used = sorted({S["hard_gate"]["gate_layer"], S["soft_gate"]["gate_layer"], S["veto"]["layer"]})
    U = T[["uid", "lccn", "group", "label_ok", "L0", "Lb"] + [f"s_{l}" for l in used] + both].copy()
    for k, y in A.items():
        U["yes_" + k] = y.astype(int)
    U.to_csv(dst / "units.csv", index=False)

    print("\nselected on val:")
    for k, v in S.items():
        print(f"  {k}: {v}")
    for title, rr, dd in (("TEST, all labels (headline)", rows, D), ("TEST, eye-checked bad labels removed", rows_clean, D_clean)):
        print(f"\n{title}")
        print(pd.DataFrame([{k: show_num(v) for k, v in r.items()} for r in rr]).to_string(index=False))
        for k, v in dd.items():
            print(f"  net {k}: {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print(f"\nlargest possible gain of any gate at the fixed config: {fixed_broken:.3f}")
    for k in ("separation", "controls", "no_caption_yes_lost", "verdict"):
        print(f"{k}: {json.dumps(out[k])}")
    print("wrote", dst)


def main():
    ap = argparse.ArgumentParser(description="Gated steering, stage 0 (CPU)")
    ap.add_argument("--nboot", type=int, default=1000)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    try:
        run(args)
    except CheckFailed as e:
        print(f"GATE_STAGE0 FAILED {config.MODEL_SLUG}: {e}", flush=True)
        sys.exit(1)
    print(f"GATE_STAGE0 OK {config.MODEL_SLUG}", flush=True)


if __name__ == "__main__":
    main()
