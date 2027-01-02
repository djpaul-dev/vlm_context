"""Gated steering, learned classifiers (GPU): presence under a caption, and caption-image conflict.

Data: the original photos of the train and val splits, in a 2 x 2 of X {present, absent} and caption
{"There is a X.", "There is no X."}. Absent items that the eye check called present or ambiguous are left out.
  pres      present (1) against absent (0), only with "There is a X.". The text is the same in both classes, so
            this learns presence under a caption, not conflict.
  agree     caption agrees with the image (1) against conflict (0), all four cells. Presence alone or the
            caption alone gives no information about this label, so it needs their combination.
  agreemlp  the same label with one hidden layer (32 units), in case the combination is not linear.
One classifier per layer, on the mean state of the X tokens and of the suffix. Lambda by val AUC.
Directions: the normal of the linear suffix classifier in state space, scaled to |push| at that layer. It
points to "present" / "agrees", so steering subtracts it.

Hidden states stay in memory. Output: <W_ROOT>/<model>/steer_gated/{learned.pt,learned_auc.csv}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "scale"))
from dvk.common import DVK, W_ROOT, Runner, config, data  # noqa: E402
from dvk.stats import auc  # noqa: E402
from extract import load_units, render  # noqa: E402
from gated_lib import CheckFailed, guarded, model_dir, write_csv  # noqa: E402

GROUPS = ("x", "suffix")
LAMS = (1e-2, 1e-1, 1.0)


def negation(x):
    """'There is no X.' Same rule as negation() in internals/v1_data.py, which cannot be imported here
    without the internals data paths."""
    x, plural, _, _ = data._np(x)
    words = x.split()
    if words[0].lower() in data.DETERMINERS and len(words) > 1:
        x = " ".join(words[1:])
    return f"There {'are' if plural else 'is'} no {x}."


def cells():
    """One row per (item, caption): present, asserted (caption says that X is there), split, prompt."""
    out = []
    for u in load_units(str(DVK / "data" / "units.jsonl"), None, 0, "train,val"):
        if u["variant"] != "orig" or u["cond"] != "asserted" or u["source"] not in ("erased", "constructed"):
            continue
        if u["source"] == "constructed" and u.get("c1") in ("present", "ambiguous"):
            continue
        for asserted in (True, False):
            cap = data.assertion(u["x"]) if asserted else negation(u["x"])
            out.append(dict(u=u, present=u["source"] == "erased", asserted=asserted, split=u["split"],
                            prompt=data.prompt_text(cap, u["question"])))
    out.sort(key=lambda c: (c["u"]["lccn"], c["u"]["uid"], c["asserted"]))
    return out


def extract_states(R, C, bs):
    """group -> (n, n_layers, hidden) bf16 on CPU, and L."""
    acts, L, t0 = {g: [] for g in GROUPS}, [], time.time()
    for b in range(0, len(C), bs):
        cb = C[b:b + bs]
        inputs, pos = R.build([c["prompt"] for c in cb], [render(c["u"]) for c in cb])
        o = R.forward_capture(inputs, pos, list(GROUPS))
        for g in GROUPS:
            acts[g].append(o[g])
        L += o["L"].tolist()
        if (b // bs) % 20 == 0:
            print(f"  {b + len(cb)}/{len(C)} {(b + len(cb)) / (time.time() - t0):.2f} units/s", flush=True)
    return {g: torch.cat(v) for g, v in acts.items()}, np.array(L)


def fit_mlp(X, y, dev, hidden=32, steps=300):
    X, y = X.to(dev), torch.as_tensor(y, dtype=torch.float32, device=dev)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = (X - mu) / sd
    gen = torch.Generator().manual_seed(0)
    W1 = (torch.randn(Z.shape[1], hidden, generator=gen) / Z.shape[1] ** 0.5).to(dev).requires_grad_()
    w2 = (torch.randn(hidden, generator=gen) / hidden ** 0.5).to(dev).requires_grad_()
    b1, b2 = torch.zeros(hidden, device=dev, requires_grad=True), torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([W1, b1, w2, b2], lr=3e-3, weight_decay=0.1)
    for _ in range(steps):
        opt.zero_grad()
        z = torch.relu(Z @ W1 + b1) @ w2 + b2
        torch.nn.functional.binary_cross_entropy_with_logits(z, y).backward()
        opt.step()
    return dict(W1=W1.detach().cpu(), b1=b1.detach().cpu(), w2=w2.detach().cpu(), b2=b2.detach().cpu(), mu=mu.cpu(), sd=sd.cpu())


def run(args):
    from gated_lib import score
    from readout_scale import DEV, GProbe
    C = cells()
    R = Runner()
    print(f"[{config.MODEL_SLUG}] units {len(C)}, attention {R.model.config._attn_implementation}", flush=True)
    acts, L = extract_states(R, C, args.batch_size)
    col = lambda k: np.array([c[k] for c in C])  # noqa: E731
    present, asserted, split = col("present"), col("asserted"), col("split")
    labels = {"pres": (present.astype(int), asserted), "agree": ((present == asserted).astype(int), np.ones(len(C), bool))}
    va = split == "val"
    scorers, rows = {}, []
    for g in GROUPS:
        for li in range(R.n_layers):
            X = acts[g][:, li].float()
            fits = {}
            for kind, (y, use) in labels.items():
                tr, v = use & (split == "train"), use & va
                Xtr, Xv = X[torch.from_numpy(tr)], X[torch.from_numpy(v)]
                tried = [(lam, GProbe(lam).fit(Xtr, y[tr])) for lam in LAMS]
                lam, p = max(tried, key=lambda t: auc(t[1].score(Xv), y[v]))
                fits[kind] = (dict(w=p.w.cpu(), b=p.b.cpu(), mu=p.mu.cpu(), sd=p.sd.cpu()), lam)
            y, _ = labels["agree"]
            fits["agreemlp"] = (fit_mlp(X[torch.from_numpy(split == "train")], y[split == "train"], DEV), 0.1)
            for kind, (p, lam) in fits.items():
                scorers[f"{kind}:{g}:{li}"] = p
                s = score(p, X).numpy()
                y = labels["pres" if kind == "pres" else "agree"][0]
                rows.append(dict(kind=kind, group=g, layer=li, lam=lam,
                                 auc_val=auc(s[va], y[va]) if kind != "pres" else auc(s[va & asserted], y[va & asserted]),
                                 # within one caption, the agree label is presence (or its opposite)
                                 auc_val_asserted=auc(s[va & asserted], y[va & asserted]),
                                 auc_val_negated=auc(s[va & ~asserted], y[va & ~asserted])))
        print(g, "fitted", flush=True)
    write_csv(model_dir() / "learned_auc.csv", rows)
    push = torch.load(W_ROOT / config.MODEL_SLUG / "steer" / "dirs.pt", weights_only=False)["suffix"]["push"]
    dirs = {}
    for kind in ("pres", "agree"):
        n = torch.stack([scorers[f"{kind}:suffix:{li}"]["w"] / scorers[f"{kind}:suffix:{li}"]["sd"] for li in range(R.n_layers)])
        dirs[kind] = n / n.norm(dim=-1, keepdim=True) * push.norm(dim=-1, keepdim=True)
        cos = torch.nn.functional.cosine_similarity(dirs[kind], push, dim=-1)
        print(f"cos({kind}, push) by layer:", [round(v, 2) for v in cos.tolist()])
    yes = {f"{'present' if p else 'absent'}, {'is a' if a else 'is no'} X": float((L[(present == p) & (asserted == a)] > 0).mean())
           for p in (True, False) for a in (True, False)}
    meta = dict(model=config.MODEL_ID, attn=R.model.config._attn_implementation, n=len(C), n_train=int((~va).sum()),
                yes_rate=yes, torch=torch.__version__, transformers=__import__("transformers").__version__)
    torch.save(dict(scorers=scorers, dirs=dirs, meta=meta), model_dir() / "learned.pt")
    print(json.dumps(meta))
    for kind in ("pres", "agree", "agreemlp"):
        b = max((r for r in rows if r["kind"] == kind), key=lambda r: r["auc_val"])
        print("best on val:", {k: round(v, 3) if isinstance(v, float) else v for k, v in b.items()})
    if not all(torch.isfinite(v).all() for p in scorers.values() for v in p.values()):
        raise CheckFailed("a classifier has NaN weights")
    return f"{len(scorers)} classifiers"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    model_dir().mkdir(parents=True, exist_ok=True)
    guarded("GATE_LEARN", lambda: run(args))


if __name__ == "__main__":
    main()
