"""R1 step 4, and the checks of brief 8.3 and 8.4 that need no GPU.

  - positions() for every matched item and absent partner under every caption it has (its asserts run);
  - evidence and control token sets for the 208 matched items, with counts;
  - DJ's control boxes recomputed against his erase rows for the 20 parity items;
  - overlays for 12 random matched items (seed 0): photo, boxes, chosen cells.

Outputs: $VLMCTX_SCRATCH/internals/figs/overlays/overlay_<item>.jpg and one contact sheet,
internals/report/box_overlays.jpg.

    sbatch --cpus-per-task=4 internals/slurm/cpu_py.sh internals/scripts/r1_layout.py
"""
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "internals"))
import harness as H  # noqa: E402
from vlm_context import config  # noqa: E402

CONDS = config.CONDITIONS
COL = {"evidence": "#f47230", "ctrl1": "#257de0", "ctrl2": "#00b894", "ctrl3": "#f2a600"}  # SLOTS of scripts/analyze.py
LONG_SIDE, TILE_W, N_OVERLAYS = 768, 480, 12


def rgba(hex_, a):
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5)) + (a,)


def overlay(it, img, sets, rows, cols):
    """Photo with the evidence boxes, DJ's control boxes, and the cells of E and of each control set."""
    s = LONG_SIDE / max(img.size)
    W, Hh = round(img.size[0] * s), round(img.size[1] * s)
    base = img.resize((W, Hh)).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cell = lambda k: (k % cols / cols * W, k // cols / rows * Hh, (k % cols + 1) / cols * W, (k // cols + 1) / rows * Hh)  # noqa: E731
    for name, alpha in (("ctrl3", 70), ("ctrl2", 70), ("ctrl1", 105), ("evidence", 120)):
        toks = sets["evidence"] if name == "evidence" else (sets[name]["tokens"] if sets[name]["valid"] else [])
        for k in toks:
            d.rectangle(cell(k), fill=rgba(COL[name], alpha))
    for c in range(1, cols):
        d.line([(c / cols * W, 0), (c / cols * W, Hh)], fill=(255, 255, 255, 40), width=1)
    for r in range(1, rows):
        d.line([(0, r / rows * Hh), (W, r / rows * Hh)], fill=(255, 255, 255, 40), width=1)
    for b in sets["ctrl1"]["boxes"]:
        d.rectangle((b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh), outline=rgba(COL["ctrl1"], 255), width=2)
    for b in it["boxes"]:
        d.rectangle((b[0] * W, b[1] * Hh, b[2] * W, b[3] * Hh), outline=(255, 0, 0, 255), width=3)
    out = Image.alpha_composite(base, lay).convert("RGB")
    strip = Image.new("RGB", (W, 40), "white")
    ds = ImageDraw.Draw(strip)
    font = ImageFont.load_default(size=13)
    sizes = " ".join(f"{c}={len(sets[c]['tokens']) if sets[c]['valid'] else 'invalid'}" for c in ("ctrl1", "ctrl2", "ctrl3"))
    ds.text((4, 3), f"{it['id']}  X = {it['x']}  grid {rows}x{cols}", fill="black", font=font)
    ds.text((4, 21), f"|E|={len(sets['evidence'])} (orange; boxes red)  {sizes} (blue, green, yellow)  box_area={sets['box_area']:.2f}",
            fill="black", font=font)
    full = Image.new("RGB", (W, Hh + 40), "white")
    full.paste(strip, (0, 0))
    full.paste(out, (0, 40))
    return full


def main():
    print(f"free space on scratch: {H.require_free_space():.1f} GB")
    h = H.load_processor_only()
    items = H.load_items()
    by_id = {it["id"]: it for it in items}
    matched = H.matched_items(items)
    erase = H.dj_rows("erase.jsonl")
    parity_ids = (REPO / "internals" / "parity_items.txt").read_text().split()

    # ---- positions for every matched item and partner under every caption
    t0 = time.time()
    stats = defaultdict(lambda: defaultdict(list))
    merged_newline, n_calls, examples = Counter(), 0, {}
    grids, all_sets = {}, {}
    for n, it in enumerate(matched):
        img = H.open_image(it["lccn"])
        for item in (it, by_id[H.partner_id(it["id"])]):
            assert item["lccn"] == it["lccn"]
            for cond in CONDS:
                if item["captions"].get(cond) is None:
                    continue
                inputs, pos = h.prepare(item, cond, img)
                n_calls += 1
                ids = inputs["input_ids"][0]
                key = (item["kind"], cond)
                for g in ("caption_pos", "question_pos", "xq_pos", "xc_pos", "tail_pos"):
                    stats[key][g].append(len(pos[g]))
                stats[key]["S"].append(pos["S"])
                if len(pos["caption_pos"]) and "\n" in h.tok.decode([int(ids[pos["caption_pos"][-1]])]):
                    merged_newline[key] += 1
                assert len(pos["tail_pos"]) == 5, (item["id"], cond, len(pos["tail_pos"]))
                xq_text = h.tok.decode(ids[pos["xq_pos"]].tolist())
                if item["kind"] == "present" and cond == "none":
                    grids[item["id"]] = (pos["rows"], pos["cols"])
                    all_sets[item["id"]] = H.control_sets(item, pos["rows"], pos["cols"])
                    if n < 3:
                        examples[item["id"]] = xq_text
        if n % 40 == 0:
            print(f"  {n + 1} of {len(matched)} matched items, {n_calls} prompts, {time.time() - t0:.0f}s", flush=True)
    print(f"positions(): {n_calls} prompts passed every assert in {time.time() - t0:.0f}s")
    print("question tokens that overlap X, first items:", examples)
    print("\n| kind | cond | n | S | caption tokens | question tokens | xq tokens | xc empty | caption's last token holds the newline |")
    print("|---|---|---|---|---|---|---|---|---|")
    rng_ = lambda v: f"{min(v)} to {max(v)}" if v else "n/a"  # noqa: E731
    for kind in ("present", "absent"):
        for cond in CONDS:
            st = stats.get((kind, cond))
            if not st:
                continue
            print(f"| {kind} | `{cond}` | {len(st['S'])} | {rng_(st['S'])} | {rng_(st['caption_pos'])} (median {statistics.median(st['caption_pos']):.0f}) "
                  f"| {rng_(st['question_pos'])} | {rng_(st['xq_pos'])} | {sum(v == 0 for v in st['xc_pos'])} | {merged_newline[(kind, cond)]} |")

    # ---- evidence and control sets
    nE = [s["n_evidence_tokens"] for s in all_sets.values()]
    share = [s["n_evidence_tokens"] / s["n_image_tokens"] for s in all_sets.values()]
    area = [s["box_area"] for s in all_sets.values()]
    one_cell = sum(1 for i, s in all_sets.items()
                   if s["n_evidence_tokens"] == 1 and H.cell_shares(by_id[i]["boxes"], *grids[i]).max() < 0.5 - 1e-9)
    print(f"\ngrid shapes (rows x cols): {dict(Counter(grids.values()))}")
    print(f"|E| per item: min {min(nE)}, median {statistics.median(nE)}, max {max(nE)}; share of image tokens: "
          f"min {min(share):.3f}, median {statistics.median(share):.3f}, max {max(share):.3f}")
    print(f"box_area: min {min(area):.3f}, median {statistics.median(area):.3f}, max {max(area):.3f}; "
          f"items where no cell reaches 50% (largest-share cell used): {one_cell}; items where E is every image token: "
          f"{sum(s['n_evidence_tokens'] == s['n_image_tokens'] for s in all_sets.values())}")
    for c in ("ctrl1", "ctrl2", "ctrl3"):
        v = [s[c] for s in all_sets.values()]
        first = {"ctrl1": "", "ctrl2": ":c2", "ctrl3": ":c3"}[c]
        moved = sum(1 for i, s in all_sets.items() if s[c]["valid"] and not s[c]["seed"].endswith(f"{i}{first}"))
        ratio = [len(s[c]["tokens"]) / s["n_evidence_tokens"] for s in all_sets.values() if s[c]["valid"]]
        print(f"{c}: valid for {sum(x['valid'] for x in v)} of {len(v)} items; {moved} of them after trying a later suffix; "
              f"size / |E| among valid: min {min(ratio):.2f}, median {statistics.median(ratio):.2f}, max {max(ratio):.2f}")
    # why control sets are invalid: too few tokens left once E's are removed, or more than 1.25 |E|
    why = Counter()
    for i, s in all_sets.items():
        for c in ("ctrl1", "ctrl2", "ctrl3"):
            if not s[c]["valid"]:
                why[(c, "under 0.8 |E|" if len(s[c]["tokens"]) < 0.8 * s["n_evidence_tokens"] else "over 1.25 |E|")] += 1
    print("invalid control sets by reason:", {f"{c}, {r}": n for (c, r), n in sorted(why.items())})
    box_sum = {i: sum(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) for b in by_id[i]["boxes"]) for i in all_sets}
    stacked = {i for i in all_sets if box_sum[i] > 1.05 * all_sets[i]["box_area"]}
    none_valid = [i for i, s in all_sets.items() if s["n_valid_controls"] == 0]
    big = {i for i in all_sets if all_sets[i]["box_area"] > 0.5}
    print(f"items whose boxes overlap each other (summed box area over 1.05 times the union): {len(stacked)} of {len(all_sets)}; "
          f"items whose boxes cover over half the image: {len(big)}")
    print(f"the {len(none_valid)} items with no valid control set: boxes over half the image {sum(i in big for i in none_valid)}; "
          f"boxes overlap each other {sum(i in stacked and i not in big for i in none_valid)}; "
          f"neither {sum(i not in big and i not in stacked for i in none_valid)}; "
          f"their last tried sets are over 1.25 |E| in {sum(len(all_sets[i][c]['tokens']) > 1.25 * all_sets[i]['n_evidence_tokens'] for i in none_valid for c in ('ctrl1', 'ctrl2', 'ctrl3'))} "
          f"of {3 * len(none_valid)} cases")
    ov = [erase[f"{i}|none|control"]["control_overlap"] for i in all_sets]
    c1_bad = [i for i, s in all_sets.items() if not s["ctrl1"]["valid"]]
    print(f"ctrl1 invalid for {len(c1_bad)} items: DJ's control_overlap > 0 in {sum(erase[f'{i}|none|control']['control_overlap'] > 0 for i in c1_bad)} of them "
          f"(control_overlap > 0 in {sum(v > 0 for v in ov)} of all {len(ov)})")
    nv = Counter(s["n_valid_controls"] for s in all_sets.values())
    print(f"valid control sets per item: {dict(sorted(nv.items()))}; items with none (left out of D): {nv.get(0, 0)}")
    bad = [i for i in parity_ids if all_sets[i]["ctrl1"]["boxes"] != erase[f"{i}|none|control"]["control_boxes"]]
    print(f"ctrl1 boxes equal control_boxes in DJ's erase rows for {len(parity_ids) - len(bad)} of {len(parity_ids)} parity items")
    assert not bad, bad

    # ---- overlays
    H.require_free_space()
    out_dir = H.FIGS / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    H.REPORT.mkdir(parents=True, exist_ok=True)
    picks = random.Random(config.SEED).sample(sorted(all_sets), N_OVERLAYS)
    tiles = []
    for i in picks:
        it = by_id[i]
        im = overlay(it, H.open_image(it["lccn"]), all_sets[i], *grids[i])
        im.save(out_dir / f"overlay_{i}.jpg", quality=88)
        tiles.append(im.resize((TILE_W, round(im.size[1] * TILE_W / im.size[0]))))
        s = all_sets[i]
        print(f"  overlay {i}: X={it['x']!r} grid={grids[i]} |E|={s['n_evidence_tokens']} box_area={s['box_area']:.2f} "
              f"controls={[len(s[c]['tokens']) if s[c]['valid'] else None for c in ('ctrl1', 'ctrl2', 'ctrl3')]}")
    per_row = 4
    row_h = [max(t.size[1] for t in tiles[r:r + per_row]) for r in range(0, len(tiles), per_row)]
    sheet = Image.new("RGB", (per_row * TILE_W, sum(row_h)), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, (k % per_row * TILE_W, sum(row_h[:k // per_row])))
    sheet.save(H.REPORT / "box_overlays.jpg", quality=80)
    print(f"wrote {N_OVERLAYS} overlays to {out_dir} and the contact sheet to {H.REPORT / 'box_overlays.jpg'}")
    print(f"free space on scratch: {H.free_gb():.1f} GB")
    assert n_calls > 0 and len(all_sets) == 208 and len(picks) == N_OVERLAYS
    print("LAYOUT OK")


if __name__ == "__main__":
    main()
