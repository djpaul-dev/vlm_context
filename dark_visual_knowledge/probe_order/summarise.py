"""Tables and photo-clustered bootstrap CIs for the probe-order test (CPU; reads run.py outputs only).

    python probe_order/summarise.py qwen3-vl-4b-instruct [qwen3-vl-8b-instruct ...]
Writes runs/probe_order/summary.md and summary.csv.
Held-out photos only (split != train), as in run.py. CIs: 2000 resamples of photos (lccn), 95% percentile.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DVK = Path(__file__).resolve().parents[1]
OLD = Path("/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs")
ORDERS = ["ICQ", "IQC", "CIQ", "QIC", "CQI"]
BASE = {"ICQ": "IQ", "IQC": "IQ", "CIQ": "IQ", "QIC": "QI", "CQI": "QI"}
GROUPS = ["x", "last"]
B = 2000


def auc(p, n):
    p, n = np.asarray(p), np.asarray(n)
    if len(p) == 0 or len(n) == 0:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return float((r[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def score(rec, H):
    w, b, mu, sd = (np.asarray(rec[k], dtype=np.float64).reshape(-1) for k in ("w", "b", "mu", "sd"))
    return ((H.astype(np.float64) - mu) / sd) @ w + float(b[0])


def pairs_table():
    U = [json.loads(l) for l in open(DVK / "data" / "units.jsonl")]
    by = {(u["item"], u["variant"], u["cond"]): u for u in U}
    rows = []
    for u in U:
        kind = {("erased", "orig"): "P", ("constructed", "orig"): "A", ("erased", "blur"): "Bl"}.get((u["source"], u["variant"]))
        if kind is None or u["cond"] != "asserted" or (u["item"], u["variant"], "none") not in by:
            continue
        if (kind == "A" and u.get("c1") in ("present", "ambiguous")) or (kind != "A" and u.get("d1") == "yes"):
            continue
        rows.append(dict(kind=kind, uid0=by[(u["item"], u["variant"], "none")]["uid"], uid1=u["uid"], lccn=u["lccn"], split=u["split"]))
    return pd.DataFrame(rows)


def main(slugs):
    P0 = pairs_table()
    out_rows, md = [], []
    rng = np.random.default_rng(0)
    for slug in slugs:
        rdir = DVK / "runs" / "probe_order" / slug
        res = json.load(open(rdir / "results.json"))
        Z = np.load(rdir / "acts_lstar.npz", allow_pickle=True)
        P = P0.set_index("uid1").loc[list(Z["uid1"])].reset_index()   # run.py's pair order (a subset for the smoke run)
        assert list(P.uid0) == list(Z["uid0"]), "pair order differs from run.py"
        if not slug.endswith("_smoke"):
            assert len(P) == len(P0)
        held = (P.split != "train").values
        paper = torch.load(OLD / slug.replace("_smoke", "") / "main" / "readout" / "probes.pt", weights_only=False)
        newp = torch.load(rdir / "probes_QI.pt", weights_only=False)
        L = pd.read_json(rdir / "scores.jsonl", lines=True).set_index(["order", "uid"]).L
        ph = P.lccn.values[held]
        uph = np.unique(ph)
        idx_by_ph = {p: np.where(ph == p)[0] for p in uph}
        kinds = P.kind.values[held]
        boots = [np.concatenate([idx_by_ph[p] for p in rng.choice(uph, len(uph))]) for _ in range(B)]

        def stats(S0, S1):
            """S0, S1 on held-out rows -> AUC_cap(P vs A), AUC_nocap, median shift on A and P."""
            def f(ix):
                k = kinds[ix]
                s0, s1 = S0[ix], S1[ix]
                return np.array([auc(s0[k == "P"], s0[k == "A"]), auc(s1[k == "P"], s1[k == "A"]),
                                 np.median((s1 - s0)[k == "A"]), np.median((s1 - s0)[k == "P"]),
                                 auc(s1[k == "P"], s1[k == "Bl"])])
            pt = f(np.arange(len(kinds)))
            bs = np.array([f(ix) for ix in boots])
            return pt, bs

        cache = {}
        for g in GROUPS:
            for o in ORDERS:
                base = BASE[o]
                li = res["lstar_paper"][g] if base == "IQ" else res["lstar_QI"][g]
                rec = paper[f"{g}:{li}"] if base == "IQ" else newp[f"{g}:{li}"]
                S0 = score(rec, Z[f"{g}_L{li}_{base}"])[held]
                S1 = score(rec, Z[f"{g}_L{li}_{o}"])[held]
                cache[(g, o)] = stats(S0, S1)
        # answer score L
        for o in ORDERS:
            L0 = np.array([L[(BASE[o], u)] for u in P.uid0])[held]
            L1 = np.array([L[(o, u)] for u in P.uid1])[held]
            cache[("answer", o)] = stats(L0, L1)

        md.append(f"\n## {slug}\n\nHeld-out pairs: {pd.Series(kinds).value_counts().to_dict()}, photos {len(uph)}. "
                  f"Probe layers: image-first orders use the paper's probes (x L{res['lstar_paper']['x']}, last L{res['lstar_paper']['last']}); "
                  f"image-last orders use new probes trained on caption-free QI (x L{res['lstar_QI']['x']}, last L{res['lstar_QI']['last']}).\n")
        md.append("| order | readout | AUC P vs A, no caption | AUC P vs A, false caption | median shift, borrowed absent | median shift, present | "
                  "called present A: none → caption | yes rate A: none → caption |")
        md.append("|---|---|---|---|---|---|---|---|")
        ci = lambda bs, j: f"[{np.nanpercentile(bs[:, j], 2.5):.2f}, {np.nanpercentile(bs[:, j], 97.5):.2f}]"  # noqa: E731
        for g in ("x", "last", "answer"):
            for o in ORDERS:
                pt, bs = cache[(g, o)]
                r = res[o]
                cp = (f"{r[g]['called_present_nocap_A']:.1%} → {r[g]['called_present_cap_A']:.1%}" if g != "answer" else "")
                yr = f"{r['yes_nocap_A']:.1%} → {r['yes_cap_A']:.1%}" if g == "answer" else ""
                md.append(f"| {o} | {g} | {pt[0]:.3f} | {pt[1]:.3f} {ci(bs, 1)} | {pt[2]:+.2f} {ci(bs, 2)} | {pt[3]:+.2f} | {cp} | {yr} |")
                out_rows.append(dict(model=slug, order=o, readout=g, auc_nocap=pt[0], auc_cap=pt[1], auc_cap_lo=np.nanpercentile(bs[:, 1], 2.5),
                                     auc_cap_hi=np.nanpercentile(bs[:, 1], 97.5), shift_A=pt[2], shift_A_lo=np.nanpercentile(bs[:, 2], 2.5),
                                     shift_A_hi=np.nanpercentile(bs[:, 2], 97.5), shift_P=pt[3], auc_cap_PvBl=pt[4],
                                     called_A_nocap=res[o][g]["called_present_nocap_A"] if g != "answer" else np.nan,
                                     called_A_cap=res[o][g]["called_present_cap_A"] if g != "answer" else np.nan,
                                     yes_A_nocap=res[o]["yes_nocap_A"], yes_A_cap=res[o]["yes_cap_A"],
                                     yes_P_nocap=res[o]["yes_nocap_P"], yes_P_cap=res[o]["yes_cap_P"]))
        # paired differences against the paper's order
        md.append("\nPaired differences against ICQ (same photos resampled together):\n")
        md.append("| readout | order | Δ AUC (false caption) | Δ median shift, borrowed absent |")
        md.append("|---|---|---|---|")
        for g in ("x", "last", "answer"):
            for o in ORDERS[1:]:
                if g == "x" and BASE[o] == "QI":
                    continue
                d = cache[(g, o)][1] - cache[(g, "ICQ")][1]
                dp = cache[(g, o)][0] - cache[(g, "ICQ")][0]
                md.append(f"| {g} | {o} − ICQ | {dp[1]:+.3f} [{np.nanpercentile(d[:, 1], 2.5):+.3f}, {np.nanpercentile(d[:, 1], 97.5):+.3f}] | "
                          f"{dp[2]:+.2f} [{np.nanpercentile(d[:, 2], 2.5):+.2f}, {np.nanpercentile(d[:, 2], 97.5):+.2f}] |")
        md.append(f"\nParity with the stored paper scores (ICQ and IQ re-run): {json.dumps(res['parity_vs_stored'])}\n")
    pd.DataFrame(out_rows).to_csv(DVK / "runs" / "probe_order" / "summary.csv", index=False)
    (DVK / "runs" / "probe_order" / "summary.md").write_text("# Probe-order test: summary\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
