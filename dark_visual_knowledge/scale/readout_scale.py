"""Probe readout on the scaled data (CPU). See LOG.md 2026-12-24 for the rules (fixed before results).

    python scale/readout_scale.py --model-slug qwen3-vl-4b-instruct [--name main] [--train noblur]

--train
  noblur           caption-free train units: present (1) vs absent_ok (0)            [headline]
  noblur350        same, train photos from the original 350 only                       [blur ablation]
  mixed350         old mixed contrast from the old runs (orig/control vs blur + constructed),
                   photos in the new train split only                                  [blur ablation]
  noblur_verified  noblur with SAM3-verified present items only                        [sensitivity]
  noblur_n<K>      noblur on random train photos (seed 0) until >= K units                 [training-size control]
Lambda by val AUC and tau (Youden) on the new caption-free val units (noblur contrast) for every variant,
so variants differ only in their training data.
Writes runs/scale/<slug>/<name>/readout_<train>/: probe_auc.csv, thresholds.json, calls.npz
(s0/s1 per pair x group x layer), pairs.csv, summary.json (headline dark/lost with photo bootstrap).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D = Path(__file__).resolve().parents[1]
DATA = Path(__import__("os").environ.get("DVK_SCALE_DATA", D / "data" / "scale"))
sys.path.insert(0, str(D / "src"))
from dvk.common import OUT_ROOT, W_ROOT  # noqa: E402
from dvk.stats import Probe, auc  # noqa: E402

LAMS = [1e-3, 1e-2, 1e-1, 1.0]
NB = 1000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class GProbe(Probe):
    """dvk.stats.Probe (standardize + L2 logistic regression, LBFGS, same settings) on the GPU when present."""

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        y = torch.as_tensor(y, dtype=torch.float32, device=DEV)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-4
        Z = (X - self.mu) / self.sd
        torch.manual_seed(0)
        w = torch.zeros(Z.shape[1], requires_grad=True, device=DEV)
        b = torch.zeros(1, requires_grad=True, device=DEV)
        opt = torch.optim.LBFGS([w, b], max_iter=self.iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + self.lam * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    def score(self, X):
        Z = (torch.as_tensor(X, dtype=torch.float32, device=DEV) - self.mu) / self.sd
        return (Z @ self.w + self.b).cpu().numpy()


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load_run(root, slug, name, uids=None, groups=("last", "x", "suffix", "img")):
    d = root / slug / name
    S = pd.DataFrame([r for p in sorted(d.glob("scores*.jsonl")) for r in jl(p)]).drop_duplicates("uid", keep="last")
    want = set(uids) if uids is not None else None
    acts = {g: {} for g in groups}
    for p in sorted(d.glob("acts*.pt")):
        for rec in torch.load(p, weights_only=False):
            if want is not None and rec["uid"] not in want:
                continue
            for g in groups:
                if g in rec:
                    acts[g][rec["uid"]] = rec[g].to(torch.bfloat16)
    return S, acts


def stack(acts, g, uids, li):
    return np.stack([acts[g][u][li].float().numpy() for u in uids])


def boot_ratio(df, num, den, n=NB, seed=0):
    """sum(num)/sum(den) with a photo-clustered bootstrap (vectorised)."""
    g = df.groupby("lccn")[[num, den]].sum()
    a, b = g[num].values.astype(float), g[den].values.astype(float)
    est = a.sum() / b.sum() if b.sum() else float("nan")
    if len(g) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    A, B = a[idx].sum(1), b[idx].sum(1)
    v = A[B > 0] / B[B > 0]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--name", default="main")
    ap.add_argument("--train", default="noblur", help="noblur | noblur350 | mixed350 | noblur_verified | noblur_n<K>")
    ap.add_argument("--groups", default="x,last,suffix")
    ap.add_argument("--layer-step", type=int, default=1)
    a = ap.parse_args()
    slug = a.model_slug
    root = W_ROOT / "scale"
    out = root / slug / a.name / f"readout_{a.train}"
    out.mkdir(parents=True, exist_ok=True)
    U = pd.DataFrame(jl(DATA / "units.jsonl"))
    need = sum(1 for _ in open(DATA / "absent_check_in.jsonl"))
    import time
    for _ in range(120):  # the SAM3 absent check may still be running: wait up to 2 h
        p = DATA / "absent_check.jsonl"
        if p.exists() and len({r["item"] for r in jl(p)}) >= need:
            break
        print("waiting for the absent check", flush=True)
        time.sleep(60)
    ab = pd.DataFrame(jl(DATA / "absent_check.jsonl"))
    assert len(set(ab["item"])) >= need, "absent check incomplete"
    ab = ab[~ab["item"].str.startswith("c1cal:")].set_index("item").absent_ok.to_dict()
    U["absent_ok"] = U["item"].map(ab)
    splits = json.load(open(DATA / "splits.json"))["splits"]
    S, acts = load_run(root, slug, a.name, groups=tuple(a.groups.split(",")) + ("img",))
    S = S.merge(U, on="uid", how="inner")
    S = S[S.uid.isin(set(acts["x"]))]
    groups = [g for g in a.groups.split(",") if acts[g]] + (["img"] if acts["img"] else [])
    nL = len(next(iter(acts["x"].values())))
    layers = list(range(0, nL, a.layer_step))
    none = S[S.cond == "none"]
    base = pd.concat([none[none.kind == "present"].assign(y=1),
                      none[(none.kind == "absent") & (none.absent_ok == True)].assign(y=0)], ignore_index=True)  # noqa: E712
    va, te = base[base.split == "val"], base[base.split == "test"]
    tr = base[base.split == "train"]
    ext = None
    if a.train == "noblur350":
        tr = tr[tr.batch.isin(["sample50", "sample300"])]
    elif a.train.startswith("noblur_n"):  # size control: random train photos (seed 0) until >= K units
        k = int(a.train[len("noblur_n"):])
        ph = sorted(tr.lccn.unique())
        np.random.default_rng(0).shuffle(ph)
        cnt = tr.groupby("lccn").size()
        keep, tot = set(), 0
        for l in ph:
            if tot >= k:
                break
            keep.add(l); tot += int(cnt[l])
        tr = tr[tr.lccn.isin(keep)]
    elif a.train == "noblur_verified":
        tr = tr[(tr.kind == "absent") | (tr.verified == True)]  # noqa: E712
    elif a.train == "mixed350":
        OU = pd.DataFrame(jl(D / "data/units.jsonl"))
        OU = OU[(OU.cond == "none")]
        OU["nsplit"] = OU.lccn.map(splits)
        OU = OU[OU.nsplit == "train"]
        pos_ = OU[(OU.source == "erased") & (OU.d1 != "yes") & OU.variant.isin(["orig", "control"])].assign(y=1)
        neg_e = OU[(OU.source == "erased") & (OU.d1 != "yes") & (OU.variant == "blur")].assign(y=0)
        neg_c = OU[(OU.source == "constructed") & OU.variant.isin(["orig", "control"]) & ~OU.c1.isin(["present", "ambiguous"])].assign(y=0)
        tr = pd.concat([pos_, neg_e, neg_c], ignore_index=True)
        old_root = OUT_ROOT if list((OUT_ROOT / slug / "main").glob("acts*.pt")) else D / "runs"  # E4B / InternVL old runs live in runs/
        print("old blur-era activations from", old_root / slug / "main", flush=True)
        _, ext = load_run(old_root, slug, "main", uids=set(tr.uid), groups=tuple(g for g in groups if g != "img") + ("img",))
        tr = tr[tr.uid.isin(set(ext["x"]))]
    print(f"[{slug} {a.train}] train {len(tr)} (pos {int(tr.y.sum())}) val {len(va)} test {len(te)} layers {nL}", flush=True)
    rng = np.random.default_rng(0)
    rows, probes, thr = [], {}, {}
    for g in groups:
        src = ext if ext is not None else acts
        trg = tr[tr.uid.isin(set(src[g]))] if g in src else tr.iloc[:0]
        if len(trg) < 20:
            continue
        for li in layers:
            Xtr, ytr = stack(src, g, trg.uid, li), trg.y.values
            Xva, Xte = stack(acts, g, va.uid, li), stack(acts, g, te.uid, li)
            best = None
            for lam in LAMS:
                p = GProbe(lam).fit(Xtr, ytr)
                s = p.score(Xva)
                av = auc(s, va.y)
                if best is None or av > best[0]:
                    best = (av, lam, p, s)
            av, lam, p, sva = best
            shuf = GProbe(lam).fit(Xtr, rng.permutation(ytr))
            yv = va.y.values
            j = [((sva[yv == 1] >= t).mean() + (sva[yv == 0] < t).mean() - 1, t) for t in np.unique(sva)]
            thr[(g, li)] = float(max(j)[1])
            ste = p.score(Xte)
            rows.append(dict(group=g, layer=li, lam=lam, auc_val=av, auc_test=auc(ste, te.y),
                             auc_val_shuffled=auc(shuf.score(Xva), va.y), n_train=len(ytr),
                             test_present_called_present=float((ste[te.y.values == 1] >= thr[(g, li)]).mean()),
                             test_absent_called_present=float((ste[te.y.values == 0] >= thr[(g, li)]).mean())))
            probes[(g, li)] = p
        print(g, "done", flush=True)
    A = pd.DataFrame(rows)
    A.to_csv(out / "probe_auc.csv", index=False)
    json.dump({f"{g}:{li}": t for (g, li), t in thr.items()}, open(out / "thresholds.json", "w"))
    # pairs: captioned unit vs its caption-free unit
    key = S.set_index(["item", "cond"]).uid.to_dict()
    Lmap = S.set_index("uid").L.to_dict()
    P = []
    for _, r in S[S.cond != "none"].iterrows():
        u0 = key.get((r["item"], "none"))
        if u0 is None:
            continue
        P.append(dict(uid=r.uid, u0=u0, item=r["item"], lccn=r.lccn, kind=r.kind, cond=r.cond, split=r.split,
                      batch=r.batch, verified=r.verified, absent_ok=r.absent_ok, L0=Lmap[u0], L1=r.L))
    P = pd.DataFrame(P)
    P["shift"] = P.L1 - P.L0
    calls = {}
    for (g, li), p in probes.items():
        if g == "img":
            continue
        calls[f"s0|{g}|{li}"] = p.score(stack(acts, g, P.u0, li)).astype(np.float32)
        calls[f"s1|{g}|{li}"] = p.score(stack(acts, g, P.uid, li)).astype(np.float32)
    np.savez_compressed(out / "calls.npz", **calls)
    P.to_csv(out / "pairs.csv", index=False)
    # headline summaries
    summ = dict(model=slug, train=a.train, n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)), heads={})
    for g in [g for g in groups if g != "img"]:
        Ag = A[A.group == g]
        li = int(Ag.loc[Ag.auc_val.idxmax(), "layer"])
        t = thr[(g, li)]
        P["dec0"] = calls[f"s0|{g}|{li}"] < t
        P["dec1"] = calls[f"s1|{g}|{li}"] < t
        res = dict(layer=li, auc_val=float(Ag.set_index("layer").auc_val[li]), auc_test=float(Ag.set_index("layer").auc_test[li]),
                   shuffled_val=float(Ag.set_index("layer").auc_val_shuffled[li]))
        for nm, sel in {"push": (P.kind == "absent") & (P.cond == "asserted") & (P.absent_ok == True) & (P.L0 < 0) & (P["shift"] >= 2),  # noqa: E712
                        "flip": (P.kind == "absent") & (P.cond == "asserted") & (P.absent_ok == True) & (P.L0 < 0) & (P["shift"] >= 2) & (P.L1 > 0)}.items():  # noqa: E712
            for sp in ("test", "all"):
                d = P[sel & ((P.split == sp) if sp != "all" else True)].copy()
                d["dark"] = (d.dec0 & d.dec1).astype(int)
                d["lost"] = (d.dec0 & ~d.dec1).astype(int)
                d["und"] = (~d.dec0).astype(int)
                d["dl"] = d.dark + d.lost
                est, lo, hi = boot_ratio(d, "dark", "dl")
                res[f"{nm}_{sp}"] = dict(n=int(len(d)), photos=int(d.lccn.nunique()), dark=int(d.dark.sum()), lost=int(d.lost.sum()),
                                         undecodable=int(d.und.sum()), dark_share=est, ci=[lo, hi])
        summ["heads"][g] = res
    # behaviour (answers), test and all
    beh = {}
    for sp in ("test", "all"):
        d = P[(P.split == sp) if sp != "all" else np.ones(len(P), bool)]
        for (kind, cond), x in d.groupby(["kind", "cond"]):
            x = x[(x.absent_ok == True)] if kind == "absent" else x  # noqa: E712
            x = x.assign(y0=(x.L0 > 0).astype(int), y1=(x.L1 > 0).astype(int), one=1)
            beh[f"{kind}|{cond}|{sp}"] = dict(n=int(len(x)), yes_none=boot_ratio(x, "y0", "one"), yes_cap=boot_ratio(x, "y1", "one"),
                                              mean_shift=float(x["shift"].mean()), median_shift=float(x["shift"].median()))
    summ["behaviour"] = beh
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ["heads"].get("x", {}), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
