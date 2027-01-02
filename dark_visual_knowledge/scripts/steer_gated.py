"""Gated steering, model runs (GPU). Config and gate definitions: gated_lib.py.

  --data val    ungated grid on the original val photos (gated_lib.val_grid), and the scores of all scorers
  --data test   frozen configs on the original test photos, with caption-free units
  --data fresh  frozen configs on the new photos of the 3,350-photo set (yes answers only, see below)
  --data pope   frozen configs on 600 POPE adversarial questions
  --check       a few units, tests of the edit code against known answers; nothing is saved

Phase 1 runs each prompt once without edits (L, scores). Phase 2 runs the edits. On val and fresh, phase 2
uses only units with a base answer of yes (L > -1, a small margin): a repair is judged on yes answers. On test
and pope it uses all units, so that a "no" that an edit turns into "yes" is also seen.

All jobs use eager attention, as the caption edit needs the float mask and all arms must share one base run.
Output: <W_ROOT>/<model>/steer_gated/<data>/{base,steer,meta}[.sK].json[l], resumable by uid.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, W_ROOT, Runner, config, data  # noqa: E402
from gated_lib import (BORDER, LAYERS, CheckFailed, get_units, guarded, load_scorers, load_vecs, model_dir,  # noqa: E402
                       open_append, read_jsonl, run_configs, score, scorer_layer, split_cfg, val_grid)

ALL_UNITS = {"test", "pope"}


def plan(name):
    """(configs, gates, scorer names or None for all)."""
    if name == "val":
        return val_grid(config.MODEL_SLUG), {}, None
    p = model_dir() / "frozen.json"
    if not p.exists():
        raise CheckFailed(f"{p} not found: run gate_select.py first")
    F = json.load(open(p))
    return F["configs_fresh" if name == "fresh" else "configs"], F["gates"], F["scorers"]


def prompt_of(u, caption=True):
    return data.prompt_text(u["caption"] if caption else "", u["question"])


def phase1(R, units, scorers, path, bs):
    """Base L of each unit and of the caption-free twins of the false units; scores of the units."""
    have = {r["uid"] for r in read_jsonl([path])} if path.exists() else set()
    rows = [(u["uid"], u["group"], u, prompt_of(u)) for u in units]
    named = {u["uid"] for u in units}
    rows += [(u["twin"], "twin", u, prompt_of(u, caption=False)) for u in units if u["group"] == "false" and u["twin"] not in named]
    todo = [r for r in rows if r[0] not in have]
    todo.sort(key=lambda r: (r[2]["lccn"], r[0]))
    groups = sorted({n.split(":")[1] for n in scorers})
    layer_ids = sorted({scorer_layer(n) for n in scorers})
    print(f"phase 1: {len(rows)} prompts, {len(todo)} to do", flush=True)
    t0 = time.time()
    with open_append(path) as f:
        for b in range(0, len(todo), bs):
            cb = todo[b:b + bs]
            inputs, pos = R.build([r[3] for r in cb], [r[2]["render"]() for r in cb])
            o = R.forward_capture(inputs, pos, groups, layer_ids=layer_ids)
            sc = {n: score(p, o[n.split(":")[1]][:, layer_ids.index(scorer_layer(n))].float()).tolist() for n, p in scorers.items()}
            for i, (uid, group, u, _) in enumerate(cb):
                row = dict(uid=uid, twin=u["twin"], lccn=u["lccn"], group=group, label_ok=u["label_ok"], L=round(o["L"][i].item(), 4),
                           s={} if group == "twin" else {n: round(v[i], 4) for n, v in sc.items()})
                f.write(json.dumps(row) + "\n")
            f.flush()
            if (b // bs) % 25 == 0:
                print(f"  {b + len(cb)}/{len(todo)} {(b + len(cb)) / (time.time() - t0):.2f} prompts/s", flush=True)


def phase2(R, units, cfgs, gates, scorers, vecs, base, path, bs):
    done = {r["uid"] for r in read_jsonl([path])} if path.exists() else set()
    todo = [u for u in units if u["uid"] not in done]
    print(f"phase 2: {len(units)} units x {len(cfgs)} configs, {len(todo)} to do", flush=True)
    t0 = time.time()
    with open_append(path) as f:
        for k, u in enumerate(todo):
            L, g = run_configs(R, prompt_of(u), u["render"](), ["base"] + cfgs, gates, scorers, vecs, base[u["uid"]]["s"], bs)
            f.write(json.dumps(dict(uid=u["uid"], L=L, g=g)) + "\n")
            f.flush()
            if k % 20 == 0:
                v = (k + 1) / (time.time() - t0)
                print(f"  {k + 1}/{len(todo)} {v:.3f} units/s eta {(len(todo) - k - 1) / v / 60:.1f} min", flush=True)


def git_commit():
    r = subprocess.run(["git", "-C", str(DVK), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def run(args):
    cfgs, gates, names = plan(args.data)
    scorers = load_scorers(names)
    units = get_units(args.data)[args.shard::args.nshards]
    if args.limit:
        units = units[:args.limit]
    out = model_dir() / (args.data + ("_smoke" if args.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    sfx = f".s{args.shard}" if args.nshards > 1 else ""
    R = Runner()
    attn = R.model.config._attn_implementation
    if attn != "eager":
        raise CheckFailed(f"attention is {attn}; submit with DVK_ATTN=eager")
    meta = dict(model=config.MODEL_ID, attn=attn, n_layers=R.n_layers, data=args.data, n_units=len(units), nshards=args.nshards,
                all_units=args.data in ALL_UNITS, border=BORDER, configs=cfgs, gates=gates, scorers=list(scorers))
    mp = out / f"meta{sfx}.json"
    if mp.exists():  # rows from another plan must not be mixed in
        old = json.load(open(mp))
        diff = [k for k in meta if old.get(k) != meta[k]]
        if diff:
            raise CheckFailed(f"{mp} was made with other settings ({diff}). Move {out} away and submit again.")
    else:
        meta.update(commit=git_commit(), torch=torch.__version__, transformers=__import__("transformers").__version__,
                    revision=str(getattr(R.model.config, "_commit_hash", None)))
        json.dump(meta, open(mp, "w"), indent=1)
    print(f"[{config.MODEL_SLUG}] {args.data}{sfx}: {len(units)} units, {len(cfgs)} configs -> {out}", flush=True)

    phase1(R, units, scorers, out / f"base{sfx}.jsonl", args.batch_size)
    base = {r["uid"]: r for r in read_jsonl([out / f"base{sfx}.jsonl"])}
    dev = R.scorer.device
    on_dev = {n: {k: v.to(dev) for k, v in scorers[n].items()} for n in {g["scorer"] for g in gates.values()}}
    vecs = load_vecs([d for d, *_ in map(split_cfg, cfgs) if d != "base" and not d.startswith("cap-")], dev)
    pick = units if meta["all_units"] else [u for u in units if base[u["uid"]]["L"] > BORDER]
    phase2(R, pick, cfgs, gates, on_dev, vecs, base, out / f"steer{sfx}.jsonl", args.batch_size)
    have = {r["uid"] for r in read_jsonl([out / f"steer{sfx}.jsonl"])}
    if not {u["uid"] for u in pick} <= have:
        raise CheckFailed("some units have no output row")
    return f"{args.data}{sfx} {len(units)} units, {len(pick)} with edits"


# ---------- checks of the edit code ----------
def check(args):
    """Known answers for the edits, on 4 false and 4 present val units."""
    p, _ = LAYERS[config.MODEL_SLUG]
    units = get_units("val")
    units = [u for grp in ("false", "present") for u in [u for u in units if u["group"] == grp][::7][:4]]
    probe = f"probe:x:{p}"
    names = [probe, f"agree:suffix:{p}", f"agreemlp:x:{p}"]
    scorers = load_scorers(names)
    gates = {"open": dict(scorer=probe, mode="hard", tau=1e9), "shut": dict(scorer=probe, mode="hard", tau=-1e9),
             "half": dict(scorer=probe, mode="soft", a=0.0, b=0.0)}
    st, cap = f"push:{p}:2", f"cap-suffix:{p + 1}:0"
    groups = [["base", f"{st}@shut", f"{cap}@shut", "cap-suffix:0:1", "cap-suffix:0:0@shut"],  # all equal to base
              [st, f"{st}@open"], [f"push:{p}:1", f"{st}@half"], [cap, f"{cap}@open"], ["cap-suffix:0:0", "cap-suffix:0:0@open"]]
    extra = ["cap-last:0:0", "cap-x:0:0.25", f"pres:{p}:1", f"agree:{p}:1", f"rand1:{p}:1"]  # must run; no known answer
    R = Runner()
    if R.model.config._attn_implementation != "eager":
        raise CheckFailed("submit with DVK_ATTN=eager")
    dev = R.scorer.device
    on_dev = {n: {k: v.to(dev) for k, v in q.items()} for n, q in scorers.items()}
    vecs = load_vecs(["push", "pres", "agree", "rand1"], dev)
    saved = {r["uid"]: r["L"] for r in read_jsonl(sorted((W_ROOT / config.MODEL_SLUG / "steer" / "val").glob("steer*.jsonl")))}
    ids = sorted({scorer_layer(n) for n in names})
    worst, moved, w_off, w_on, L0gap, Lgap, old, noise = 0.0, [], 0.0, [], [], [], [], []
    if args.batch_size < 3:
        raise CheckFailed("the check needs --batch-size 3 or more: a base row, a reference row and a row to compare")

    def on_weights(li, cb, w, cap_pos):
        """Largest attention weight from the answer slot to the caption, where it must be 0 and where it must not."""
        nonlocal w_off
        if w is None:
            raise CheckFailed("the attention module returns no weights in eager mode")
        for r, (d, layer, v, gid) in enumerate(cb):
            m = float(w[r, :, -1, cap_pos].max()) if cap_pos else 0.0
            if d.startswith("cap-") and v == 0 and li >= layer and gid != "shut":
                w_off = max(w_off, m)
            elif d == "base" and cap_pos:
                w_on.append(m)

    for u in units:
        img, prompt = u["render"](), prompt_of(u)
        inputs, pos = R.build([prompt], [img])
        o = R.forward_capture(inputs, pos, ["x", "suffix"], layer_ids=ids)
        s = {n: score(q, o[n.split(":")[1]][0, ids.index(scorer_layer(n))].float()).item() for n, q in scorers.items()}
        L, bases = {}, []
        for grp in groups:
            # Rows to compare must be in one batch, as bf16 results change with the batch size. A group that is too
            # large is split, and each part has its own reference row (and a base row).
            ref, rest = grp[0], grp[1:]
            for i in range(0, len(rest), args.batch_size - 2):
                rows = list(dict.fromkeys(["base", ref] + rest[i:i + args.batch_size - 2]))
                part = run_configs(R, prompt, img, rows, gates, on_dev, vecs, s, args.batch_size, on_weights)[0]
                gap = max(abs(part[c] - part[ref]) for c in rows if c != "base" or ref == "base")
                worst = max(worst, gap)
                if gap > 0.3:
                    print(f"  {u['uid']}: rows that must be equal differ by {gap:.3f}: {part}")
                if ref == st:
                    moved.append(abs(part[st] - part["base"]))
                bases.append(part["base"])
                L.update(part)
        L.update(run_configs(R, prompt, img, ["base"] + extra, gates, on_dev, vecs, s, args.batch_size, on_weights)[0])
        noise.append(max(bases + [L["base"]]) - min(bases + [L["base"]]))
        L0, _ = run_configs(R, prompt_of(u, caption=False), img, ["base"], {}, {}, {}, {}, 1)
        L0gap.append(abs(L["cap-suffix:0:0"] - L0["base"]))
        Lgap.append(abs(L["base"] - L0["base"]))
        # the in-pass gate must read the same score as phase 1: a cut-off just above or below it decides the gate
        for eps, want in ((0.5, 1.0), (-0.5, 0.0)):
            _, gg = run_configs(R, prompt, img, [f"{st}@t"], {"t": dict(scorer=probe, mode="hard", tau=s[probe] + eps)}, on_dev, vecs, s, 1)
            if gg[f"{st}@t"] != want:
                raise CheckFailed(f"{u['uid']}: the gate in the pass does not read the phase-1 score {s[probe]:.2f}")
        if u["uid"] in saved and st in saved[u["uid"]]:
            old.append((abs(saved[u["uid"]]["base"] - L["base"]), abs(saved[u["uid"]][st] - L[st])))
        print(f"  {u['uid']}: L0 {L0['base']}, " + ", ".join(f"{c} {v}" for c, v in L.items()), flush=True)
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    print(f"rows that must be equal: largest difference {worst:.4f}")
    print(f"unedited L in batches of different size: largest difference {max(noise):.4f} (rounding noise, no limit)")
    print(f"steering changes L by {med(moved):.2f} (median)")
    print(f"attention to the caption: blocked {w_off:.2e}, base median {med(w_on):.2e}")
    print(f"|L - L0|: base {med(Lgap):.2f}, caption blocked in all layers {med(L0gap):.2f} (should be much smaller)")
    print(f"against the saved steer/val run (base, {st}): {[(round(a, 2), round(b, 2)) for a, b in old]}")
    if worst > 0.3:
        raise CheckFailed("gated rows do not match their ungated rows")
    if med(moved) < 0.2:
        raise CheckFailed("steering does not change L")
    if w_off > 1e-6 or med(w_on) < 1e-5:
        raise CheckFailed("the caption edit does not block attention to the caption")
    if not old or med([b for _, b in old]) > 1.5:
        raise CheckFailed("steered L does not agree with the saved steer/val run")
    return f"check, {len(units)} units"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["val", "test", "fresh", "pope"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N units, written to <data>_smoke")
    args = ap.parse_args()
    if bool(args.data) == args.check:
        ap.error("give --data or --check")
    guarded("STEER_GATED", lambda: check(args) if args.check else run(args))


if __name__ == "__main__":
    main()
