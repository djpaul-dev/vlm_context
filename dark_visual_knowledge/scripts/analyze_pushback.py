"""Push-back: tables and decisions (CPU). Definitions and rules: PUSHBACK.md.

  --stage gate      ablation tables for val and test; the parts that pass on val -> parts.json
  --stage report    neurons, senders, edge tests and the verdict for each part -> results/
  --stage compare   one table over all models that have a report (run once, after all models)

All intervals: 95% bootstrap over photos, 1,000 draws, seed 0.
"""
import argparse
import json

import pandas as pd

from pushback_lib import (SMOKE, W_ROOT, CheckFailed, boot, config, freeze, guarded, out_dir, parts, passed_parts, read_jsonl, slug,
                          write_csv)

MODES = ("zero", "mean", "twin")
MIN_CHECK = 0.25   # a smaller check on val is not worth the later stages (the old checks are 0.45 to 4.3)
FEW = ("all", "conflict:top5%", "rand0:top5%")


def rows_of(name, need=True):
    p = out_dir() / name
    rows = read_jsonl([p]) if p.exists() else []
    if need and not rows:
        raise CheckFailed(f"{p} not found or empty")
    return rows


def show(title, table):
    print(f"\n{title}")
    print(pd.DataFrame(table).to_string(index=False))


def flat(name, b):
    return {name: b["est"], f"{name}_lo": b["lo"], f"{name}_hi": b["hi"]}


# ---------- gate ----------
def check_of(r, part, mode):
    """Rise of L under the false caption when the part is changed, minus the rise without a caption (0 for the twin swap)."""
    k, a, n = f"{part}|{mode}", r["L"]["asserted"], r["L"]["none"]
    return (a[k] - a["base"]) - (n[k] - n["base"] if k in n else 0.0)


def ablation(split):
    rows, out = rows_of(f"ablate_{split}.jsonl"), []
    absent, present = ([r for r in rows if r["group"] == g] for g in ("absent", "present"))
    no = [r for r in absent if r["L"]["asserted"]["base"] <= 0 and r["L"]["none"]["base"] <= 0]
    cand, comp = parts()
    for part in cand + comp:
        for m in MODES:
            k = f"{part}|{m}"
            stat = lambda rs: boot([r["lccn"] for r in rs], [check_of(r, part, m) for r in rs])  # noqa: E731, B023
            flips = lambda cap: sum(r["L"][cap].get(k, -1.0) > 0 for r in no) / len(no) if no else float("nan")  # noqa: E731, B023
            a = stat(absent)
            out.append(dict(split=split, part=part, mode=m, n=a["n"], **flat("check", a), **flat("check_present", stat(present)),
                            borrowed=stat([r for r in absent if r["kind"] == "borrowed"])["est"],
                            blurred=stat([r for r in absent if r["kind"] == "blurred"])["est"],
                            label_ok=stat([r for r in absent if r["label_ok"]])["est"],
                            n_no=len(no), no_to_yes=round(flips("asserted"), 3), no_to_yes_none=round(flips("none"), 3)))
    return out


def gate():
    table = ablation("val") + ablation("test")
    write_csv(out_dir() / "ablate_summary.csv", table)
    show("check = rise of L under the false caption minus the rise without a caption (X absent)", table)
    good = {(t["part"], t["mode"]): t["check_lo"] > 0 and t["check"] >= MIN_CHECK for t in table if t["split"] == "val"}
    ok = [p for p in parts()[0] if SMOKE or good[p, "mean"] or good[p, "twin"]]
    freeze(out_dir() / "parts.json", dict(passed=ok, dropped=[p for p in parts()[0] if p not in ok]))
    return f"gate: passed {ok or 'none'} of {parts()[0]}"


# ---------- report ----------
def neurons(part):
    rows = rows_of(f"swap_{slug(part)}.jsonl")
    info = json.load(open(out_dir() / f"swap_{slug(part)}_info.json"))
    G = {g: [r for r in rows if r["group"] == g] for g in ("absent", "present")}
    d = lambda r, k, cap="asserted": r["L"][cap][k] - r["L"][cap]["base"]  # noqa: E731
    table = []
    for k in [k for k in rows[0]["L"]["asserted"] if k != "base"]:
        A = G["absent"]
        name, _, size = k.partition(":")
        n = info["n_units"] if k == "all" else info["top5"] if size == "top5%" else int(size)
        table.append(dict(units=k, k=n, share_of_units=round(n / info["n_units"], 5),
                          **flat("effect", boot([r["lccn"] for r in A], [d(r, k) for r in A])),
                          **flat("recovered", boot([r["lccn"] for r in A], [d(r, k) for r in A], [d(r, "all") for r in A])),
                          effect_present=boot([r["lccn"] for r in G["present"]], [d(r, k) for r in G["present"]])["est"]))
    caps = [dict(caption=cap, x=g, units=k, n=len(rs), **flat("effect", boot([r["lccn"] for r in rs], [d(r, k, cap) for r in rs])))
            for cap in ("asserted", "negated", "mention", "neutral") for g, rs in G.items() for k in FEW]
    return table, caps


def top_units(part, n=50):
    """The n best units of the main ranking on train, and where in the question the scores come from."""
    import torch
    A = torch.load(out_dir() / f"attr_{slug(part)}.pt", weights_only=True)
    w = A["absent"]["score"].shape[1]
    order = (A["absent"]["score"] - A["present"]["score"]).flatten().argsort(descending=True)[:n].tolist()
    units = [dict(rank=i + 1, layer=A["layers"][u // w], unit=u % w,
                  **{f"{q}_{g}": round(float(A[g][q][u // w, u % w]), 5) for g in ("absent", "present") for q in ("score", "direct", "act")})
             for i, u in enumerate(order)]
    where = [dict(x=g, positions=t, score_sum=round(v, 4)) for g in ("absent", "present") for t, v in A["where"][g].items()]
    return units, where


def paths(part):
    rows, out = rows_of(f"path_final_{slug(part)}.jsonl"), []
    ph = [r["lccn"] for r in rows]
    for k in [k for k in rows[0]["L"] if k != "base"]:
        v = [r["L"][k] - r["L"]["base"] for r in rows]
        donor = k.split("|")[0].replace("edge-", "")
        tot = [r["L"][f"{donor}|total"] - r["L"]["base"] for r in rows]
        out.append(dict(donor=k.split("|")[0], sender=k.split("|")[1], n=len(rows), **flat("effect", boot(ph, v)),
                        share_of_total=boot(ph, v, tot)["est"]))
    own = []
    if "own" in rows[0]:
        for t in ("caption", "image", "x"):
            a = [r["own"]["asserted"][t] - r["own"]["asserted"]["base"] for r in rows]
            n = [r["own"]["none"][t] - r["own"]["none"]["base"] if t in r["own"]["none"] else 0.0 for r in rows]
            own.append(dict(blocked_target=t, **flat("effect", boot(ph, a)), **flat("minus_no_caption", boot(ph, [p - q for p, q in zip(a, n)]))))
    look = [dict(head=h, source=s, **{t: round(sum(r["look"][h][s][t] for r in rows) / len(rows), 4) for t in ("caption", "image", "x")})
            for h in rows[0]["look"] for s in ("last", "x")]
    return out, own, look


def verdict(part, twin, N, P, picks):
    """The decision rule of PUSHBACK.md, section 6, on test."""
    if twin["check_lo"] <= 0:
        return "NOT CONFIRMED: the check of the caption response is not above 0 on test"
    if part.startswith("attn"):
        return "ATTENTION PART: the neuron rule does not apply. See the head and edge tables"
    n = {t["units"]: t for t in N}
    top, rand = n["conflict:top5%"]["recovered"], max(t["recovered"] for k, t in n.items() if k.startswith("rand"))
    edges = [f"{d}<-{t['sender']}" for d in ("image", "caption") for t in P if t["donor"] == f"edge-{d}" and t["sender"] in ("caption", "image")
             and (t["effect_lo"] > 0 if picks[d]["sign"] > 0 else t["effect_hi"] < 0)]
    facts = f"top 5% recover {top:.2f}, random at most {rand:.2f}, edges that pass: {edges or 'none'}"
    if top >= 0.5 and rand < 0.1 and edges:
        return f"CIRCUIT ({facts})"
    if top < 0.5 and n["check:top5%"]["recovered"] >= 0.5 and rand < 0.1:
        return f"SPARSE BUT NOT SPECIFIC TO THE CONFLICT ({facts}; the 'check' ranking recovers {n['check:top5%']['recovered']:.2f})"
    return f"DISTRIBUTED ({facts})"


def report():
    dst = out_dir() / "results"
    dst.mkdir(exist_ok=True)
    abl = {(t["part"], t["mode"], t["split"]): t for t in pd.read_csv(out_dir() / "ablate_summary.csv").to_dict("records")}
    summary = {}
    for part in passed_parts():
        s = slug(part)
        N, caps = neurons(part)
        best, where = top_units(part)
        P, own, look = paths(part)
        picks = json.load(open(out_dir() / f"path_picks_{s}.json"))
        print(f"\n===== {config.MODEL_SLUG} {part}")
        show("units: L rises by 'effect' when they get their caption-free values (X absent, 'There is a X.')", N)
        show("the same swap under other captions", caps)
        show("train: sum of the unit scores by position in the question", where)
        show("train: the best units of the main ranking", best[:10])
        show("senders: change of L when only the receiver sees the donor's version of the sender (test)", P)
        if own:
            show("own edges of the attention part blocked", own)
        show("mean attention weight of the chosen heads", look)
        for name, t in (("units", N), ("captions", caps), ("top_units", best), ("positions", where), ("paths", P), ("own_edges", own), ("attention", look)):
            if t:
                write_csv(dst / f"{s}_{name}.csv", t)
        half = [t["k"] for t in N if t["units"].startswith("conflict") and t["recovered"] >= 0.5]
        top = {d: [p["sender"] for p in P if p["donor"] == d and p["sender"].split(":")[0] in ("attn", "mlp", "ple")] for d in ("image", "caption")}
        v = verdict(part, abl[part, "twin", "test"], N, P, picks)
        summary[part] = dict(verdict=v, units_for_half=min(half) if half else None, n_units=max(t["k"] for t in N), top_senders=top,
                             heads={d: picks[d]["heads"] for d in ("image", "caption")},
                             **{f"check_{m}": [abl[part, m, "test"][k] for k in ("check", "check_lo", "check_hi")] for m in MODES})
        print(f"\nverdict {part}: {v}")
    json.dump(summary, open(dst / "summary.json", "w"), indent=1)
    return "report: " + ("; ".join(f"{p}: {v['verdict'].split(' (')[0].split(':')[0]}" for p, v in summary.items()) or "no part passed the gate")


# ---------- compare ----------
def compare():
    from transformers import AutoConfig
    out = []
    for d in sorted(W_ROOT.glob("*/pushback")):
        if not (d / "ablate_summary.csv").exists():
            continue
        meta = json.load(open(d / "meta.json"))
        cfg = AutoConfig.from_pretrained(meta["model"]).get_text_config()
        rows = read_jsonl([d / "ablate_test.jsonl"])
        A = [r["L"] for r in rows if r["group"] == "absent" and r["L"]["none"]["base"] <= 0]
        rate = round(sum(L["asserted"]["base"] > 0 for L in A) / len(A), 3)
        rep = json.load(open(d / "results" / "summary.json")) if (d / "results" / "summary.json").exists() else {}
        for t in pd.read_csv(d / "ablate_summary.csv").to_dict("records"):
            if t["split"] == "test" and t["mode"] == "mean":
                lo, _, hi = t["part"].split(":")[1].partition("-")
                q = rep.get(t["part"], {})
                out.append(dict(model=d.parent.name, part=t["part"], depth=f"{int(lo) / meta['n_layers']:.2f}-{(int(hi or lo) + 1) / meta['n_layers']:.2f}",
                                check_mean=t["check"], lo=t["check_lo"], hi=t["check_hi"], check_twin=(q.get("check_twin") or [None])[0],
                                units_for_half=q.get("units_for_half"), n_units=q.get("n_units"), no_to_yes_by_caption=rate,
                                image_senders=" ".join(q.get("top_senders", {}).get("image", [])),
                                caption_senders=" ".join(q.get("top_senders", {}).get("caption", [])),
                                verdict=q.get("verdict", "not carried on").split(" (")[0], layers=meta["n_layers"], hidden=cfg.hidden_size,
                                heads=cfg.num_attention_heads, mlp=cfg.intermediate_size, commit=meta["commit"][:7]))
    if not out:
        raise CheckFailed(f"no finished model in {W_ROOT}")
    write_csv(W_ROOT / "pushback_compare.csv", out)
    show("all models, test photos. This table describes; five models cannot show a cause", out)
    return f"compare: {len({t['model'] for t in out})} models -> {W_ROOT / 'pushback_compare.csv'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gate", "report", "compare"])
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 50)
    guarded("ANALYZE_PUSHBACK" + ("_SMOKE" if SMOKE else ""), {"gate": gate, "report": report, "compare": compare}[a.stage])


if __name__ == "__main__":
    main()
