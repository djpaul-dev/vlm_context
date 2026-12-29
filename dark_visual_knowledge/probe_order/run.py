"""Does the order of image, caption and question change what the presence probe reads? (Section 7 follow-up)

Paper setting: the paper's units, the paper's probes (readout/probes.pt, trained on caption-free image-first units),
false caption "There is a X." (asserted). Qwen3-VL-4B / 8B.

Orders of the user turn (I = image, C = "Caption: There is a X.", Q = "Question: Is there a X in this image?"):
  ICQ (the paper's order), IQC, CIQ, QIC, CQI.  Without a caption: IQ (image first) or QI (image last).
Two probe positions:
  x     the X tokens in the question (the paper's probe position)
  last  the last position (where the answer is read)
Causal attention decides what each position can see:
  x in IQC sees the image but not the caption   -> should equal no caption (checked, not assumed)
  x in QIC, CQI sees no image                   -> presence cannot be decoded there (sanity check)
  last sees everything in every order.
Image-first orders (ICQ, IQC, CIQ) are read with the paper's probes; their caption-free reference is IQ.
Image-last orders (QIC, CQI) get new probes trained the same way (readout.py 'mixed' rule, lambda and layer by val
AUC, threshold by Youden on val) on caption-free QI units; their reference is QI.

Pairs (held-out photos for every reported number): present (erased/orig), borrowed absent (constructed/orig, c1 not
present/ambiguous), blurred absent (erased/blur, d1 != yes), each caption-free vs asserted.

    python probe_order/run.py
Output: runs/probe_order/<model>/{scores.jsonl, results.json, sweep.csv, acts_lstar.npz, probes_QI.pt}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DVK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DVK / "src"))
sys.path.insert(0, str(DVK / "scripts"))
sys.path.insert(0, str(DVK / "subspace"))
from dvk.common import Runner, config  # noqa: E402
from extract import render  # noqa: E402
from geometry import auc, orth, pcs, proj_out  # noqa: E402

OLD = Path("/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs")
ORDERS = ["ICQ", "IQC", "CIQ", "QIC", "CQI"]
IMAGE_FIRST = {"ICQ": "IQ", "IQC": "IQ", "CIQ": "IQ", "QIC": "QI", "CQI": "QI"}
LAMS = [1e-3, 1e-2, 1e-1, 1.0]
GROUPS = ["x", "last"]


def segments(order, cap, q):
    cs, qs = (f"Caption: {cap}" if cap else None), f"Question: {q}"
    return {"IQ": [("image", None), ("text", qs)],
            "QI": [("text", f"{qs}\n"), ("image", None)],
            "ICQ": [("image", None), ("text", f"{cs}\n{qs}")],
            "IQC": [("image", None), ("text", f"{qs}\n{cs}")],
            "CIQ": [("text", f"{cs}\n"), ("image", None), ("text", qs)],
            "QIC": [("text", f"{qs}\n"), ("image", None), ("text", cs)],
            "CQI": [("text", f"{cs}\n{qs}\n"), ("image", None)]}[order]


class Extractor:
    def __init__(self, R):
        self.R, self.proc, self.tok = R, R.proc, R.tok
        self.pad = "<|image_pad|>"

    def build(self, order, u, img):
        cap = u["caption"] if u["cond"] != "none" else ""
        assert bool(cap) == (order not in ("IQ", "QI")), (order, u["uid"])
        user = [{"type": "image"} if k == "image" else {"type": "text", "text": t} for k, t in segments(order, cap, u["question"])]
        msgs = [{"role": "system", "content": [{"type": "text", "text": config.SYSTEM_PROMPT}]}, {"role": "user", "content": user}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[[img]], return_tensors="pt").to(self.R.scorer.device)
        ids = inputs["input_ids"][0].tolist()
        n_img = sum(1 for t in ids if t == self.R.image_token_id)
        full = text.replace(self.pad, self.pad * n_img)
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        assert list(enc["input_ids"]) == ids, "re-tokenized text differs from input_ids"
        q = u["question"]
        u0 = full.index("<|im_start|>user\n")
        q0 = full.index(f"Question: {q}", u0) + len("Question: ")
        a0 = q0 + q.find(" there ") + len(" there")
        a1 = q0 + q.rfind(" in this image?")
        xs = [j for j, (s, e) in enumerate(enc["offset_mapping"]) if s < a1 and e > a0]
        assert xs, u["uid"]
        return text, inputs, [dict(x=xs, last=len(ids) - 1)]


class GProbe:
    """dvk.stats.Probe (standardize, L2 logistic regression, LBFGS), on the GPU."""

    def __init__(self, lam):
        self.lam = lam

    def fit(self, X, y, dev="cuda"):
        X = torch.as_tensor(X, dtype=torch.float32, device=dev)
        y = torch.as_tensor(y, dtype=torch.float32, device=dev)
        mu, sd = X.mean(0), X.std(0) + 1e-4
        Z = (X - mu) / sd
        torch.manual_seed(config.SEED)
        w = torch.zeros(Z.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + self.lam * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.w, self.b, self.mu, self.sd = w.detach().cpu(), b.detach().cpu(), mu.cpu(), sd.cpu()
        return self

    def score(self, X):
        return (((torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd) @ self.w + self.b).numpy()


def as_rec(p):
    return dict(w=p.w, b=p.b, mu=p.mu, sd=p.sd, lam=p.lam)


def score(rec, H):
    w, b, mu, sd = (np.asarray(rec[k], dtype=np.float64).reshape(-1) for k in ("w", "b", "mu", "sd"))
    return ((H.astype(np.float64) - mu) / sd) @ w + float(b[0] if b.size else b)


def youden(s, y):
    best = (-2, 0.0)
    for t in np.unique(s):
        j = (s[y == 1] >= t).mean() + (s[y == 0] < t).mean() - 1
        if j > best[0]:
            best = (j, float(t))
    return best[1]


def main():
    slug = config.MODEL_SLUG
    rd = OLD / slug / "main" / "readout"
    out = DVK / "runs" / "probe_order" / slug
    out.mkdir(parents=True, exist_ok=True)
    U = [json.loads(l) for l in open(DVK / "data" / "units.jsonl")]
    by = {(u["item"], u["variant"], u["cond"]): u for u in U}
    pairs = []
    for u in U:
        kind = {("erased", "orig"): "P", ("constructed", "orig"): "A", ("erased", "blur"): "Bl"}.get((u["source"], u["variant"]))
        if kind is None or u["cond"] != "asserted" or (u["item"], u["variant"], "none") not in by:
            continue
        if (kind == "A" and u.get("c1") in ("present", "ambiguous")) or (kind != "A" and u.get("d1") == "yes"):
            continue
        pairs.append(dict(kind=kind, u0=by[(u["item"], u["variant"], "none")], u1=u))
    none = [u for u in U if u["cond"] == "none"]
    ok = lambda u: u.get("d1") != "yes"  # noqa: E731
    train_units = [(u, 1) for u in none if u["source"] == "erased" and ok(u) and u["variant"] in ("orig", "control")] + \
                  [(u, 0) for u in none if u["source"] == "erased" and ok(u) and u["variant"] == "blur"] + \
                  [(u, 0) for u in none if u["source"] == "constructed" and u["variant"] in ("orig", "control") and u.get("c1") not in ("present", "ambiguous")]
    lim = int(__import__("os").environ.get("DVK_LIMIT", "0"))
    if lim:   # smoke test: a random sample of pairs and training units
        rng = np.random.default_rng(0)
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), lim, replace=False))]
        train_units = [train_units[i] for i in sorted(rng.choice(len(train_units), 4 * lim, replace=False))]
        out = out.parent / (out.name + "_smoke")
        out.mkdir(parents=True, exist_ok=True)
    jobs = [("IQ", p["u0"]) for p in pairs] + [(o, p["u1"]) for o in ORDERS for p in pairs]
    qi = {p["u0"]["uid"]: p["u0"] for p in pairs}
    qi.update({u["uid"]: u for u, _ in train_units})
    jobs += [("QI", u) for u in qi.values()]
    jobs.sort(key=lambda j: (j[1]["lccn"], j[1]["item"], j[1]["variant"]))   # consecutive jobs share an image
    print(f"[{slug}] pairs {pd.Series([p['kind'] for p in pairs]).value_counts().to_dict()}, probe-training units {len(train_units)}, "
          f"forward passes {len(jobs)}", flush=True)

    # ---------------- extraction (activations stay in memory; only small files go to home)
    R = Runner()
    E = Extractor(R)
    nL, d = R.n_layers, R.model.config.text_config.hidden_size if hasattr(R.model.config, "text_config") else R.model.config.hidden_size
    A = {g: np.zeros((len(jobs), nL, d), dtype=np.float16) for g in GROUPS}
    Ls, index = np.zeros(len(jobs)), {}
    t0 = time.time()
    img_cache = {}
    for k, (order, u) in enumerate(jobs):
        key = (u["item"], u["variant"])
        if key not in img_cache:
            img_cache = {key: render(u)}       # jobs are not sorted by image; keep one
        img = img_cache[key]
        text, inputs, pos = E.build(order, u, img)
        if k < 20 and order in ("ICQ", "IQ"):  # the paper's prompt and X positions, exactly
            from vlm_context import data
            p = data.prompt_text(u["caption"] if order == "ICQ" else "", u["question"])
            assert text == R.scorer.render(p, True), "ICQ/IQ text differs from the paper's prompt"
            _, pos_ref = R.build([p], [img])
            assert pos_ref[0]["x"] == pos[0]["x"], (pos_ref[0]["x"], pos[0]["x"])
        res = R.forward_capture(inputs, pos, GROUPS)
        for g in GROUPS:
            A[g][k] = res[g][0].float().numpy().astype(np.float16)
        Ls[k] = float(res["L"][0])
        index[(order, u["uid"])] = k
        if k % 500 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{len(jobs)} {(k + 1) / el:.1f}/s eta {(len(jobs) - k - 1) / ((k + 1) / el) / 60:.0f} min", flush=True)
    with open(out / "scores.jsonl", "w") as f:
        for (order, uid), k in index.items():
            f.write(json.dumps(dict(order=order, uid=uid, L=round(Ls[k], 4))) + "\n")
    del R
    torch.cuda.empty_cache()

    # ---------------- probes
    paper = torch.load(rd / "probes.pt", weights_only=False)
    pauc = pd.read_csv(rd / "probe_auc.csv")
    thr = json.load(open(rd / "thresholds.json"))
    lstar = {g: int(pauc[pauc.group == g].sort_values(["auc_val", "layer"], ascending=[False, True]).iloc[0].layer) for g in GROUPS}
    probes = {"IQ": {g: {li: paper[f"{g}:{li}"] for li in range(nL)} for g in GROUPS}}
    taus = {"IQ": {g: thr[f"{g}:{lstar[g]}"] for g in GROUPS}}
    best = {"IQ": dict(lstar)}
    # new probes on caption-free image-last units
    tr = [(u, y) for u, y in train_units if u["split"] == "train"]
    va = [(u, y) for u, y in train_units if u["split"] == "val"]
    itr = [index[("QI", u["uid"])] for u, _ in tr]
    iva = [index[("QI", u["uid"])] for u, _ in va]
    ytr, yva = np.array([y for _, y in tr]), np.array([y for _, y in va])
    probes["QI"], taus["QI"], best["QI"], auc_rows = {g: {} for g in GROUPS}, {}, {}, []
    for g in GROUPS:
        for li in range(nL):
            Xtr, Xva = A[g][itr, li].astype(np.float32), A[g][iva, li].astype(np.float32)
            cand = []
            for lam in LAMS:
                p = GProbe(lam).fit(Xtr, ytr)
                p.lam = lam
                cand.append((auc(p.score(Xva)[yva == 1], p.score(Xva)[yva == 0]), lam, p))
            a, lam, p = max(cand, key=lambda c: c[0])
            probes["QI"][g][li] = as_rec(p)
            auc_rows.append(dict(order="QI", group=g, layer=li, lam=lam, auc_val=a))
        A_ = pd.DataFrame([r for r in auc_rows if r["group"] == g])
        best["QI"][g] = int(A_.sort_values(["auc_val", "layer"], ascending=[False, True]).iloc[0].layer)
        li = best["QI"][g]
        taus["QI"][g] = youden(score(probes["QI"][g][li], A[g][iva, li]), yva)
        print(f"  new QI probe {g}: layer {li}, val AUC {A_.auc_val.max():.3f}", flush=True)
    pd.DataFrame(auc_rows).to_csv(out / "probe_auc_QI.csv", index=False)
    torch.save({f"{g}:{li}": r for g in GROUPS for li, r in probes["QI"][g].items()}, out / "probes_QI.pt")

    # ---------------- analysis
    P = pd.DataFrame([dict(kind=p["kind"], uid0=p["u0"]["uid"], uid1=p["u1"]["uid"], lccn=p["u1"]["lccn"], split=p["u1"]["split"]) for p in pairs])
    held = P.split != "train"
    results, sweep = dict(model=slug, lstar_paper=lstar, lstar_QI=best["QI"], n_heldout=P[held].kind.value_counts().to_dict()), []

    # parity: new ICQ / IQ runs against the paper's stored item_calls
    I = pd.read_csv(rd / "item_calls.csv", low_memory=False).drop_duplicates("uid").set_index("uid").reindex(P.uid1)
    par = {}
    for g in GROUPS:
        li = lstar[g]
        i1 = [index[("ICQ", u)] for u in P.uid1]
        i0 = [index[("IQ", u)] for u in P.uid0]
        s1, s0 = score(probes["IQ"][g][li], A[g][i1, li]), score(probes["IQ"][g][li], A[g][i0, li])
        ref = I
        par[g] = dict(n=int(ref[f"s1_{g}_{li}"].notna().sum()), max_abs_s1=float(np.nanmax(np.abs(s1 - ref[f"s1_{g}_{li}"].values))),
                      median_abs_s1=float(np.nanmedian(np.abs(s1 - ref[f"s1_{g}_{li}"].values))),
                      max_abs_s0=float(np.nanmax(np.abs(s0 - ref[f"s0_{g}_{li}"].values))))
    ref = I
    par["L"] = dict(max_abs_L1=float(np.nanmax(np.abs(Ls[[index[("ICQ", u)] for u in P.uid1]] - ref.L1.values))),
                    max_abs_L0=float(np.nanmax(np.abs(Ls[[index[("IQ", u)] for u in P.uid0]] - ref.L0.values))))
    results["parity_vs_stored"] = par
    print("parity:", json.dumps(par), flush=True)

    for order in ORDERS:
        base = IMAGE_FIRST[order]
        i1 = np.array([index[(order, u)] for u in P.uid1])
        i0 = np.array([index[(base, u)] for u in P.uid0])
        r = {}
        # behaviour: yes rate and push (answer score L)
        L1, L0 = Ls[i1], Ls[i0]
        for k in ("P", "A", "Bl"):
            m = (P.kind == k).values & held.values
            r[f"yes_nocap_{k}"], r[f"yes_cap_{k}"] = float((L0[m] > 0).mean()), float((L1[m] > 0).mean())
            r[f"Lshift_med_{k}"] = float(np.median(L1[m] - L0[m]))
        r["answer_auc_cap_PvA"] = auc(L1[(P.kind == "P").values & held.values], L1[(P.kind == "A").values & held.values])
        for g in GROUPS:
            li = best[base][g]
            rec = probes[base][g][li]
            S0, S1 = score(rec, A[g][i0, li]), score(rec, A[g][i1, li])
            msk = {k: (P.kind == k).values & held.values for k in ("P", "A", "Bl")}
            q = {}
            q["layer"] = li
            q["auc_nocap_PvA"], q["auc_cap_PvA"] = auc(S0[msk["P"]], S0[msk["A"]]), auc(S1[msk["P"]], S1[msk["A"]])
            q["auc_nocap_PvBl"], q["auc_cap_PvBl"] = auc(S0[msk["P"]], S0[msk["Bl"]]), auc(S1[msk["P"]], S1[msk["Bl"]])
            for k in ("P", "A", "Bl"):
                q[f"shift_med_{k}"] = float(np.median(S1[msk[k]] - S0[msk[k]]))
            tau = taus[base][g]
            for k in ("P", "A"):
                q[f"called_present_nocap_{k}"], q[f"called_present_cap_{k}"] = float((S0[msk[k]] >= tau).mean()), float((S1[msk[k]] >= tau).mean())
            same = S1[msk["P"]], S1[msk["A"]]
            q["dprime_cap_PvA"] = float((same[0].mean() - same[1].mean()) / np.sqrt((same[0].var() + same[1].var()) / 2))
            q["max_abs_s1_minus_s0"] = float(np.abs(S1 - S0).max())     # 0 when the position cannot see the caption
            # caption subspace of this order (top 8 of train deltas, in the probe's standardized space) and erasure
            w, b = np.asarray(rec["w"], np.float64).reshape(-1), float(np.asarray(rec["b"]).reshape(-1)[0])
            mu, sd = np.asarray(rec["mu"], np.float64).reshape(-1), np.asarray(rec["sd"], np.float64).reshape(-1)
            Z0, Z1 = (A[g][i0, li].astype(np.float64) - mu) / sd, (A[g][i1, li].astype(np.float64) - mu) / sd
            trm = (~held).values
            D = Z1[trm] - Z0[trm]
            if q["max_abs_s1_minus_s0"] > 0.05:   # the position can see the caption
                md = D.mean(0)
                C = orth(np.concatenate([md[:, None] / np.linalg.norm(md), pcs(D, 8)], 1))[:, :8]
                wn = w / np.linalg.norm(w)
                q["k8_delta_energy_in_C_A"] = float(np.mean(((((Z1 - Z0)[msk["A"]]) @ C) ** 2).sum(1) / (((Z1 - Z0)[msk["A"]]) ** 2).sum(1)))
                q["k8_w_in_C"] = float(((C.T @ wn) ** 2).sum())
                E0, E1 = proj_out(Z0, C) @ w + b, proj_out(Z1, C) @ w + b
                q["k8_erased_auc_cap_PvA"] = auc(E1[msk["P"]], E1[msk["A"]])
                q["k8_erased_shift_med_A"] = float(np.median(E1[msk["A"]] - E0[msk["A"]]))
                wC = C @ (C.T @ w)
                q["k8_wC_auc_nocap_PvA"], q["k8_wC_auc_cap_PvA"] = auc((Z0 @ wC)[msk["P"]], (Z0 @ wC)[msk["A"]]), auc((Z1 @ wC)[msk["P"]], (Z1 @ wC)[msk["A"]])
            r[g] = q
            for lj in range(nL):
                rj = probes[base][g][lj]
                s0, s1 = score(rj, A[g][i0, lj]), score(rj, A[g][i1, lj])
                sweep.append(dict(order=order, group=g, layer=lj, auc_nocap_PvA=auc(s0[msk["P"]], s0[msk["A"]]),
                                  auc_cap_PvA=auc(s1[msk["P"]], s1[msk["A"]]), shift_med_A=float(np.median(s1[msk["A"]] - s0[msk["A"]])),
                                  shift_med_P=float(np.median(s1[msk["P"]] - s0[msk["P"]]))))
        results[order] = r
        print(order, json.dumps({g: {k: round(v, 3) if isinstance(v, float) else v for k, v in r[g].items() if k in ("layer", "auc_nocap_PvA", "auc_cap_PvA", "shift_med_A")} for g in GROUPS}), flush=True)
    json.dump(results, open(out / "results.json", "w"), indent=1)
    pd.DataFrame(sweep).to_csv(out / "sweep.csv", index=False)
    keep = {f"{g}_L{li}_{o}": A[g][[index[(o, u)] for u in (P.uid0 if o in ("IQ", "QI") else P.uid1)], li]
            for g in GROUPS for o in ("IQ", "QI", *ORDERS) for li in {lstar[g], best["QI"][g]}}
    np.savez_compressed(out / "acts_lstar.npz", **keep, uid0=P.uid0.values, uid1=P.uid1.values)
    print("PROBE ORDER OK")


if __name__ == "__main__":
    main()
