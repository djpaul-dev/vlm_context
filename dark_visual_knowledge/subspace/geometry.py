"""Section 7 follow-up: why does the presence probe still separate visible from absent X under the same false caption?

Two readings of "the caption shifts every reading toward 'present', but the difference survives":
  H1 disjoint   the caption writes into directions orthogonal to where presence is encoded; the probe direction
                picks up only a small leak, and presence is untouched.
  H2 partial    the caption writes into part of the presence code (a few directions the probe uses), but other
                presence directions are untouched, so separation survives through them.
  (H3 translation: whatever the caption writes along the probe direction is nearly the same for visible and absent X,
   so it shifts both classes without mixing them. H3 can hold under H1 or H2.)

Data: the paper's own units and probes (Section 7; activations of the X tokens, every layer), five models.
Probe = the paper's probe (readout/probes.pt, x group, val-best layer l*). Everything is computed in that probe's
standardized space z = (h - mu) / sd, where its score is w.z + b.

Items (as in scripts/dev/probe_separation.py):
  P  present X        erased/orig        none -> asserted
  A  borrowed absent  constructed/orig   none -> asserted   (c1 not present/ambiguous)
  Bl blurred absent   erased/blur        none -> asserted   (d1 != yes)
Caption shift  delta = z(asserted) - z(none) for the same item.
Subspaces are fitted on train photos; every number is reported on held-out (val + test) photos.

Measures (at l*, and a lighter sweep over layers):
  1  share of the probe's score change explained by the top-k caption subspace C_k (k PCs of train deltas)
  2  share of the probe direction w lying in C_k, against random k-dim subspaces and against the top-k PCs of the
     caption-free data (a high-variance baseline)
  3  erasure: remove C_k from every activation (project onto its complement) and apply the paper's probe: caption
     shift on A, AUC without caption, AUC with the same caption (P vs A, P vs Bl)
  4  the reverse: score with the part of w inside C_k only
  5  a new probe retrained on caption-free train data after removing C_k (is presence decodable outside C_k?)
  6  presence subspace (INLP, k directions, caption-free train data) vs caption subspace: principal angles and the
     share of caption-shift energy inside the presence subspace; caption detection (none vs asserted) after
     removing the presence subspace
  7  translation: shift along w for P vs A vs Bl, and the gap / spread with and without caption
Output: runs/subspace/geometry_<model>.json and summary CSVs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DVK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DVK / "src"))
from dvk.stats import Probe  # noqa: E402

OLD = Path("/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs")
RUNS = DVK / "runs"
Q4, Q8, G12, E4, IV = "qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "gemma-4-12b-it", "gemma-4-e4b-it", "internvl3-8b-hf"
MODELS = [Q4, Q8, G12, E4, IV]
ROOT = {m: (OLD if m in (Q4, Q8, G12) else RUNS) / m / "main" for m in MODELS}
KS = [1, 2, 4, 8, 16, 32, 64]
LAMS = [1e-3, 1e-2, 1e-1, 1.0]
OUT = RUNS / "subspace"


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def best_layer(m):
    A = pd.read_csv(ROOT[m] / "readout" / "probe_auc.csv")
    A = A[A.group == "x"]
    return int(A.sort_values(["auc_val", "layer"], ascending=[False, True]).iloc[0].layer)


def load_x(m, uids):
    want, out = set(uids), {}
    for p in sorted(ROOT[m].glob("acts*.pt")):
        for rec in torch.load(p, weights_only=False, mmap=True):
            if rec["uid"] in want and "x" in rec:
                out[rec["uid"]] = rec["x"].float().clone()
    return out


def orth(M):
    """Orthonormal basis (d x k) of the column span of M."""
    q, _ = np.linalg.qr(M)
    return q


def pcs(D, k):
    D = D - D.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    return vt[:k].T


def proj_out(Z, Bs):
    return Z - (Z @ Bs) @ Bs.T if Bs is not None and Bs.shape[1] else Z


def inlp(Z, y, k, lam):
    """k presence directions by iterative nullspace projection (each a unit vector, orthogonalized)."""
    dirs = []
    Zc = Z.copy()
    for _ in range(k):
        p = Probe(lam).fit(Zc, y)
        w = (p.w / p.sd).numpy().astype(np.float64)  # direction in Zc's space
        if dirs:
            Bq = np.stack(dirs, 1)
            w = w - Bq @ (Bq.T @ w)
        w /= np.linalg.norm(w) + 1e-12
        dirs.append(w)
        Zc = Zc - np.outer(Zc @ w, w)
    return np.stack(dirs, 1)


def fit_probe(Ztr, ytr, Zva, yva):
    best = None
    for lam in LAMS:
        p = Probe(lam).fit(Ztr, ytr)
        a = auc(p.score(Zva)[yva == 1], p.score(Zva)[yva == 0])
        if best is None or a > best[0]:
            best = (a, p)
    return best[1]


def analyse_layer(m, li, X, I, Tr, probe_rec, full=True, rng_seed=0, tau=None):
    """X: uid -> (n_layers, H); I: pairs table; Tr: caption-free probe-training rows (uid, y, split)."""
    mu, sd = probe_rec["mu"].numpy().astype(np.float64), probe_rec["sd"].numpy().astype(np.float64)
    w, b = probe_rec["w"].numpy().astype(np.float64), float(probe_rec["b"])
    Z = lambda uids: (np.stack([X[u][li].numpy() for u in uids]).astype(np.float64) - mu) / sd  # noqa: E731
    wn = w / np.linalg.norm(w)
    d = len(w)
    res = dict(model=m, layer=li, d=d)

    held = I[I.split != "train"]
    trn = I[I.split == "train"]
    Z0 = {k: Z(g.u0.values) for k, g in held.groupby("kind")}
    Z1 = {k: Z(g.uid.values) for k, g in held.groupby("kind")}
    D_tr = Z(trn.uid.values) - Z(trn.u0.values)          # caption deltas, train photos, all kinds
    res["n_train_deltas"] = len(D_tr)
    res["n_heldout"] = {k: int(len(g)) for k, g in held.groupby("kind")}
    sc = lambda Zm, ww=w, bb=b: Zm @ ww + bb  # noqa: E731

    # baseline (the paper's numbers, recomputed): shifts and AUCs
    def block(ww, bb, tag, Ztrans=None):
        T = (lambda M: M) if Ztrans is None else Ztrans
        s0 = {k: sc(T(v), ww, bb) for k, v in Z0.items()}
        s1 = {k: sc(T(v), ww, bb) for k, v in Z1.items()}
        r = {}
        for k in s0:
            r[f"{tag}shift_med_{k}"] = float(np.median(s1[k] - s0[k]))
        r[f"{tag}auc_nocap_PvA"] = auc(s0["P"], s0["A"])
        r[f"{tag}auc_cap_PvA"] = auc(s1["P"], s1["A"])
        if "Bl" in s0:
            r[f"{tag}auc_nocap_PvBl"] = auc(s0["P"], s0["Bl"])
            r[f"{tag}auc_cap_PvBl"] = auc(s1["P"], s1["Bl"])
        r[f"{tag}gap_nocap"] = float(np.median(s0["P"]) - np.median(s0["A"]))
        r[f"{tag}gap_cap"] = float(np.median(s1["P"]) - np.median(s1["A"]))
        return r

    res.update(block(w, b, ""))
    # 7 translation: spread of the shift along w, relative to the gap
    for k in Z0:
        sh = (Z1[k] - Z0[k]) @ w
        res[f"shift_iqr_{k}"] = float(np.subtract(*np.percentile(sh, [75, 25])))
        res[f"shift_corr_s0_{k}"] = float(np.corrcoef(sh, Z0[k] @ w)[0, 1])

    # caption subspace from train deltas (centered PCs plus the mean shift direction)
    mean_d = D_tr.mean(0)
    res["cos_meanshift_w"] = float(mean_d @ wn / np.linalg.norm(mean_d))
    res["frac_delta_energy_along_w"] = float(np.mean(((D_tr @ wn) ** 2) / (D_tr ** 2).sum(1)))
    res["random_dir_baseline"] = 1.0 / d
    rng = np.random.default_rng(rng_seed)
    allZ0_tr = Z(Tr[Tr.split == "train"].uid.values)
    ks = KS if full else [8]
    Cs = {}
    for k in ks:
        C = orth(np.concatenate([mean_d[:, None] / np.linalg.norm(mean_d), pcs(D_tr, k)], 1))[:, :k]
        Cs[k] = C
        r = {}
        # 1 share of the score change on held-out absent/present items explained by C_k
        for kind in Z0:
            Dh = Z1[kind] - Z0[kind]
            tot = Dh @ w
            inC = (Dh @ C) @ (C.T @ w)
            r[f"k{k}_score_shift_share_{kind}"] = float(np.median(inC) / np.median(tot)) if abs(np.median(tot)) > 1e-6 else float("nan")
            r[f"k{k}_delta_energy_in_C_{kind}"] = float(np.mean(((Dh @ C) ** 2).sum(1) / (Dh ** 2).sum(1)))
        # 2 share of w in C_k against baselines
        r[f"k{k}_w_in_C"] = float(((C.T @ wn) ** 2).sum())
        r[f"k{k}_w_in_random"] = float(np.mean([((orth(rng.standard_normal((d, k))).T @ wn) ** 2).sum() for _ in range(20)]))
        r[f"k{k}_w_in_dataPCs"] = float(((pcs(allZ0_tr, k).T @ wn) ** 2).sum())
        # 3 erase C_k, keep the paper's probe
        r.update(block(w, b, f"k{k}_erased_", Ztrans=lambda M, C=C: proj_out(M, C)))
        # 3b controls: erase k random directions, or the top-k PCs of the caption-free data
        if k in (8, 16):
            Rk = orth(rng.standard_normal((d, k)))
            r.update({kk: v for kk, v in block(w, b, f"k{k}_erasedRand_", Ztrans=lambda M, C=Rk: proj_out(M, C)).items() if "auc" in kk or "shift" in kk})
            Dk = pcs(allZ0_tr, k)
            r.update({kk: v for kk, v in block(w, b, f"k{k}_erasedDataPC_", Ztrans=lambda M, C=Dk: proj_out(M, C)).items() if "auc" in kk or "shift" in kk})
        # 4 only the part of w inside C_k
        wC = C @ (C.T @ w)
        r.update({kk: v for kk, v in block(wC, 0.0, f"k{k}_wC_").items() if "auc" in kk or "shift" in kk})
        res.update(r)
    # 2b difference-in-means presence direction (caption-free train pairs, P vs A), a probe-free check
    trP0 = Z(trn[trn.kind == "P"].u0.values)
    trA0 = Z(trn[trn.kind == "A"].u0.values)
    dm = trP0.mean(0) - trA0.mean(0)
    dmn = dm / np.linalg.norm(dm)
    res["dim_cos_with_w"] = float(dmn @ wn)
    res["dim_cos_meanshift"] = float(mean_d @ dmn / np.linalg.norm(mean_d))
    res.update({kk: v for kk, v in block(dmn, 0.0, "dim_").items() if "auc" in kk or "shift" in kk})
    if 8 in Cs:
        res["k8_dim_in_C"] = float(((Cs[8].T @ dmn) ** 2).sum())
        res.update({kk: v for kk, v in block(dmn, 0.0, "k8_erased_dim_", Ztrans=lambda M, C=Cs[8]: proj_out(M, C)).items() if "auc" in kk or "shift" in kk})
    if tau is not None and 8 in Cs:
        # fixed-threshold calls with the paper's threshold (Youden on caption-free val): share called present
        for tag, T in (("", lambda M: M), ("k8_erased_", lambda M, C=Cs[8]: proj_out(M, C))):
            for k in Z0:
                res[f"{tag}called_present_nocap_{k}"] = float((sc(T(Z0[k])) >= tau).mean())
                res[f"{tag}called_present_cap_{k}"] = float((sc(T(Z1[k])) >= tau).mean())
        # d' (pooled-sd separation) P vs A, with and without caption
        for tag, T in (("", lambda M: M), ("k8_erased_", lambda M, C=Cs[8]: proj_out(M, C))):
            for c, ZZ in (("nocap", Z0), ("cap", Z1)):
                a, bb = sc(T(ZZ["P"])), sc(T(ZZ["A"]))
                res[f"{tag}dprime_{c}_PvA"] = float((a.mean() - bb.mean()) / np.sqrt((a.var() + bb.var()) / 2))
    if full and 8 in Cs:
        # photo-clustered bootstrap (500) for the headline numbers
        C = Cs[8]
        wC = C @ (C.T @ w)
        kinds = {k: g for k, g in held.groupby("kind")}
        S = {}
        for k in ("P", "A"):
            S[k] = dict(lccn=kinds[k].lccn.values, o0=sc(Z0[k]), o1=sc(Z1[k]), e0=sc(proj_out(Z0[k], C)), e1=sc(proj_out(Z1[k], C)),
                        c0=Z0[k] @ wC, c1=Z1[k] @ wC)
        stats = {"auc_cap_PvA": lambda P, A: auc(P["o1"], A["o1"]), "k8_erased_auc_cap_PvA": lambda P, A: auc(P["e1"], A["e1"]),
                 "shift_med_A": lambda P, A: float(np.median(A["o1"] - A["o0"])), "k8_erased_shift_med_A": lambda P, A: float(np.median(A["e1"] - A["e0"])),
                 "k8_wC_auc_nocap_PvA": lambda P, A: auc(P["c0"], A["c0"]), "k8_wC_auc_cap_PvA": lambda P, A: auc(P["c1"], A["c1"])}
        ph = np.union1d(S["P"]["lccn"], S["A"]["lccn"])
        idx = {k: {p: np.where(S[k]["lccn"] == p)[0] for p in ph} for k in S}
        brng = np.random.default_rng(0)
        bs = {n: [] for n in stats}
        for _ in range(500):
            s = brng.choice(ph, len(ph))
            sub = {k: {f: S[k][f][np.concatenate([idx[k][p] for p in s])] for f in S[k] if f != "lccn"} for k in S}
            for n, fn in stats.items():
                bs[n].append(fn(sub["P"], sub["A"]))
        for n in stats:
            res[f"ci_{n}"] = [float(np.nanpercentile(bs[n], 2.5)), float(np.nanpercentile(bs[n], 97.5))]
    if full:
        # 5 retrain after removing C_k: is presence decodable outside the caption subspace?
        trR, vaR = Tr[Tr.split == "train"], Tr[Tr.split == "val"]
        Ztr, Zva = Z(trR.uid.values), Z(vaR.uid.values)
        for k in (8, 32):
            C = Cs[k]
            p = fit_probe(proj_out(Ztr, C), trR.y.values, proj_out(Zva, C), vaR.y.values)
            wr = (p.w / p.sd).numpy().astype(np.float64)
            br = float(p.b - (p.mu / p.sd).numpy() @ p.w.numpy())
            r = block(wr, br, f"retrain_k{k}_", Ztrans=lambda M, C=C: proj_out(M, C))
            r[f"retrain_k{k}_cos_with_w"] = float(wr @ wn / np.linalg.norm(wr))
            res.update(r)
        # 6 presence subspace (INLP) vs caption subspace
        lam = float(probe_rec["lam"])
        Pk = inlp(Ztr, trR.y.values.astype(float), 8, lam)
        Dh_all = np.concatenate([Z1[k] - Z0[k] for k in Z0])
        for k in (1, 2, 4, 8):
            P = Pk[:, :k]
            res[f"inlp{k}_delta_energy_in_P"] = float(np.mean(((Dh_all @ P) ** 2).sum(1) / (Dh_all ** 2).sum(1)))
            res[f"inlp{k}_meanshift_energy_in_P"] = float(((P.T @ (mean_d / np.linalg.norm(mean_d))) ** 2).sum())
            sv = np.linalg.svd(P.T @ Cs[8], compute_uv=False)
            res[f"inlp{k}_vs_C8_max_cos"] = float(sv.max())
        # presence decodable after the INLP directions are removed (how many presence directions exist)
        for k in (1, 4, 8):
            P = Pk[:, :k]
            p = fit_probe(proj_out(Ztr, P), trR.y.values, proj_out(Zva, P), vaR.y.values)
            s = lambda M, P=P, p=p: p.score(proj_out(M, P))  # noqa: E731
            res[f"after_inlp{k}_auc_nocap_PvA"] = auc(s(Z0["P"]), s(Z0["A"]))
            res[f"after_inlp{k}_auc_cap_PvA"] = auc(s(Z1["P"]), s(Z1["A"]))
        # caption detection (none vs asserted, held-out) before / after removing the presence subspace
        tr0, tr1 = Z(trn.u0.values), Z(trn.uid.values)
        Xc = np.concatenate([tr0, tr1])
        yc = np.r_[np.zeros(len(tr0)), np.ones(len(tr1))]
        H0 = np.concatenate(list(Z0.values()))
        H1 = np.concatenate(list(Z1.values()))
        for tag, P in (("none", None), ("inlp8", Pk), ("C8", Cs[8])):
            T = (lambda M: M) if P is None else (lambda M, P=P: proj_out(M, P))
            p = Probe(1e-1).fit(T(Xc), yc)
            res[f"capdetect_auc_after_{tag}"] = auc(p.score(T(H1)), p.score(T(H0)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--sweep-step", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows_main, rows_sweep = [], []
    for m in args.models.split(","):
        rd = ROOT[m] / "readout"
        I = pd.read_csv(rd / "item_calls.csv", low_memory=False)
        sel = lambda s, v, c: I[(I.source == s) & (I.variant == v) & (I.cond == c)]  # noqa: E731
        P = sel("erased", "orig", "asserted").assign(kind="P")
        A = sel("constructed", "orig", "asserted")
        A = A[~A.c1.isin(["present", "ambiguous"])].assign(kind="A")
        Bl = sel("erased", "blur", "asserted")
        Bl = Bl[~(Bl.d1 == "yes")].assign(kind="Bl")
        pairs = pd.concat([P, A, Bl], ignore_index=True)[["uid", "u0", "item", "lccn", "split", "kind"]]
        # caption-free probe-training rows (the paper's 'mixed' rule, readout.py), for retraining and INLP
        U = pd.DataFrame([json.loads(l) for l in open(DVK / "data" / "units.jsonl")])
        none = U[U.cond == "none"]
        ok = (none.source == "erased") & (none.d1 != "yes")
        pos_ = none[ok & none.variant.isin(["orig", "control"])]
        neg_e = none[ok & (none.variant == "blur")]
        neg_c = none[(none.source == "constructed") & none.variant.isin(["orig", "control"]) & ~none.c1.isin(["present", "ambiguous"])]
        Tr = pd.concat([pos_.assign(y=1), neg_e.assign(y=0), neg_c.assign(y=0)], ignore_index=True)[["uid", "y", "split"]]
        Tr = Tr[Tr.split.isin(["train", "val"])]
        uids = set(pairs.uid) | set(pairs.u0) | set(Tr.uid)
        X = load_x(m, uids)
        pairs = pairs[pairs.uid.isin(X) & pairs.u0.isin(X)]
        Tr = Tr[Tr.uid.isin(X)]
        probes = torch.load(rd / "probes.pt", weights_only=False)
        li = best_layer(m)
        print(f"[{m}] l*={li}; pairs {pairs.kind.value_counts().to_dict()}; probe-training rows {len(Tr)}", flush=True)
        tau = json.load(open(rd / "thresholds.json"))[f"x:{li}"]
        r = analyse_layer(m, li, X, pairs, Tr, probes[f"x:{li}"], full=True, tau=tau)
        rows_main.append(r)
        json.dump(r, open(OUT / f"geometry_{m}.json", "w"), indent=1)
        nL = next(iter(X.values())).shape[0]
        for lj in range(0, nL, args.sweep_step):
            if f"x:{lj}" in probes:
                rows_sweep.append(analyse_layer(m, lj, X, pairs, Tr, probes[f"x:{lj}"], full=False))
        print(f"[{m}] done", flush=True)
        del X
    pd.DataFrame(rows_main).drop(columns=[c for c in rows_main[0] if c.startswith("ci_") or c == "n_heldout"]).to_csv(OUT / "geometry_main.csv", index=False)
    pd.DataFrame(rows_sweep).drop(columns=["n_heldout"], errors="ignore").to_csv(OUT / "geometry_sweep.csv", index=False)
    print("GEOMETRY OK")


if __name__ == "__main__":
    main()
