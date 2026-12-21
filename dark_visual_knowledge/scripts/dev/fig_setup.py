"""Setup figures for the paper appendix -> figures/paper/fig_setup_items.pdf, fig_setup_prompt.pdf (+ png).
Uses the experiment's own blur (vlm_context.perturb.blur_boxes), control-box seed and question/caption builders.
python scripts/dev/fig_setup.py [item_id]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_paper as fp  # noqa: E402  (style, colours, save(); defines functions only)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from vlm_context import config, data, perturb  # noqa: E402

ITEMS = fp.SCR / "data" / "items.jsonl"
IMG = fp.SCR / "data" / "images"


def load(item_id):
    L = [json.loads(l) for l in open(ITEMS)]
    p = next(d for d in L if d["id"] == item_id)
    a = next(d for d in L if d["kind"] == "absent" and d["lccn"] == p["lccn"] and d["seg_id"] == p["seg_id"])
    return p, a


def px(box, W, H):
    return box[0] * W, box[1] * H, (box[2] - box[0]) * W, (box[3] - box[1]) * H


def fig_items(p, a):
    im = Image.open(IMG / f"{p['lccn']}.jpg").convert("RGB")
    W, H = im.size
    ctrl, _ = perturb.control_boxes(p["boxes"], seed=f"{config.SEED}:{p['id']}")
    panels = [
        ("(a) Present", im, p["boxes"], fp.BLUE, data.question(p["x"]), "Right answer: yes"),
        ("(b) Blurred", perturb.blur_boxes(im, p["boxes"]), p["boxes"], fp.BLUE, data.question(p["x"]), "Right answer: no"),
        ("(c) Blur control", perturb.blur_boxes(im, ctrl), ctrl, fp.ORANGE, data.question(p["x"]), "Right answer: yes"),
        ("(d) Borrowed", im, [], None, a["question"], f"Right answer: no\n(\u201c{a['x']}\u201d is from another photo)"),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(fp.W2, 2.05))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.25, wspace=0.06)
    for ax, (title, img, boxes, col, q, ans) in zip(axs, panels):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for b in boxes:
            ax.add_patch(Rectangle(px(b, W, H)[:2], *px(b, W, H)[2:], fill=False, ec=col, lw=1.4, ls="--"))
        ax.set_title(title, loc="left", fontweight="bold")
        ax.text(0, -0.05, q, transform=ax.transAxes, va="top", fontsize=7.8)
        ax.text(0, -0.17, ans, transform=ax.transAxes, va="top", fontsize=7.8, color=fp.INK2)
    fp.save(fig, "fig_setup_items")


def fig_prompt(p):
    im = Image.open(IMG / f"{p['lccn']}.jpg").convert("RGB")
    fig = plt.figure(figsize=(fp.W2, 1.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fp.W2)
    ax.set_ylim(0, 1.75)
    ax.axis("off")
    r = fig.canvas.get_renderer()
    y0, h = 0.80, 0.50
    ix = (0.02, 0.02 + h * im.size[0] / im.size[1])
    ax.imshow(im, extent=(ix[0], ix[1], y0, y0 + h), zorder=2)
    ax.add_patch(Rectangle((ix[0], y0), ix[1] - ix[0], h, fill=False, ec=fp.INK2, lw=0.6, zorder=3))
    q = data.question(p["x"])
    pre, post = q.split(p["x"])
    chunks = [("Caption: " + data.assertion(p["x"]), fp.ORANGE), ("Question: " + pre.strip(), fp.GREY),
              (p["x"], fp.BLUE), (post.strip(), fp.GREY), ("yes / no", fp.GREEN)]
    x, gap, pad, spans = ix[1] + 0.08, 0.05, 0.07, []
    for text, col in chunks:
        t = ax.text(x + pad, y0 + h / 2, text, va="center", ha="left", fontsize=8.5, zorder=4)
        bb = t.get_window_extent(r).transformed(ax.transData.inverted())
        w = bb.x1 - bb.x0 + 2 * pad
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=col, alpha=0.18, ec=col, lw=0.8, zorder=1))
        spans.append((x, x + w))
        x += w + gap

    def note(x0, x1, text, y=y0 - 0.06):
        xm = (x0 + x1) / 2
        ax.plot([x0 + 0.02, x0 + 0.02, x1 - 0.02, x1 - 0.02], [y + 0.02, y - 0.04, y - 0.04, y + 0.02], color=fp.INK2, lw=0.6)
        ax.text(xm, y - 0.08, text, ha="center", va="top", fontsize=7.5, color=fp.INK)

    note(*ix, "image tokens\n(attention blocking\nhides some of them)")
    note(*spans[0], "caption\n(none, or one of\nsix kinds)")
    note(*spans[2], "tokens of X\n(probe)")
    note(*spans[4], "answer slot\n(score $L$,\nlogit lens)")
    yt = y0 + h + 0.06
    xa, xb = spans[1][0], spans[4][1]
    ax.plot([xa + 0.02, xa + 0.02, xb - 0.02, xb - 0.02], [yt - 0.02, yt + 0.04, yt + 0.04, yt - 0.02], color=fp.INK2, lw=0.6)
    ax.text((xa + xb) / 2, yt + 0.08, "everything after the caption (patching)", ha="center", va="bottom", fontsize=7.5)
    total = xb + 0.02
    off = (fp.W2 - total) / 2
    ax.set_xlim(-off, fp.W2 - off)
    fp.save(fig, "fig_setup_prompt")


SEGCOL = {"seen": fp.BLUE, "inferable": fp.ORANGE, "non_visual": fp.GREEN}
SEGNAME = {"seen": "Visible (has a box)", "inferable": "Inferred", "non_visual": "Non-visual"}


def fig_segments(lccn):
    import textwrap
    c = next(d for d in map(json.loads, open(fp.SCR / "data" / "claims.jsonl")) if d["lccn"] == lccn)
    im = Image.open(IMG / f"{lccn}.jpg").convert("RGB")
    W, H = im.size
    FW, FH = fp.W2, 2.05
    fig = plt.figure(figsize=(FW, FH))
    pw = 1.95
    a = fig.add_axes([0, (FH - pw * H / W) / FH, pw / FW, pw * H / W / FH])
    a.imshow(im)
    a.axis("off")
    seen = [g for g in c["segments"] if g["label"] == "seen"]
    for k, g in enumerate(seen, 1):
        for b in g["boxes"]:
            x, y, w, h = px(b, W, H)
            a.add_patch(Rectangle((x, y), w, h, fill=False, ec=fp.BLUE, lw=1.3, ls="--"))
            a.text(x + 8, y + 8, str(k), color="white", fontsize=7.5, fontweight="bold", va="top",
                   bbox=dict(boxstyle="round,pad=0.15", fc=fp.BLUE, ec="none"))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.axis("off")
    r = fig.canvas.get_renderer()
    x0, x1, y = pw + 0.15, FW - 0.02, FH - 0.08
    ax.text(x0, y, "Archive caption", fontweight="bold", va="top")
    y -= 0.2
    import re
    from matplotlib.colors import to_rgb
    text = c["caption"]
    lab_at = [None] * len(text)
    for sp in c["spans"]:
        for q in range(sp["start"], min(sp["end"], len(text))):
            lab_at[q] = sp["label"]
    light = {k: tuple(1 - 0.25 * (1 - v) for v in to_rgb(col)) for k, col in SEGCOL.items()}

    def width(t):
        o = ax.text(0, 0, t, fontsize=8)
        bb = o.get_window_extent(r).transformed(ax.transData.inverted())
        o.remove()
        return bb.x1 - bb.x0

    sp_w = width("a a") - width("aa")
    lh, x, prev = 0.17, x0, None
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        labs = [l for ch, l in zip(w, lab_at[m.start():m.end()]) if ch.isalnum() and l]
        lab = max(set(labs), key=labs.count) if labs else None
        ww = width(w)
        if x + ww > x1:
            x, y, prev = x0, y - lh, None
        if lab:
            join = prev == lab
            xs = x - (sp_w if join else 0.012)
            ax.add_patch(Rectangle((xs, y - 0.04), x + ww + 0.012 - xs, 0.145, fc=light[lab], ec="none", zorder=1))
        ax.text(x, y, w, fontsize=8, va="baseline", zorder=2)
        x += ww + sp_w
        prev = lab
    y -= 0.3
    cw = (x1 - x0) / 3
    for j, lab in enumerate(("seen", "inferable", "non_visual")):
        cx, yy = x0 + j * cw, y
        ax.add_patch(Rectangle((cx, yy - 0.01), 0.09, 0.09, fc=light[lab], ec="none"))
        ax.text(cx + 0.13, yy, SEGNAME[lab], fontweight="bold", fontsize=8, va="bottom")
        yy -= 0.08
        k = 0
        for g in c["segments"]:
            if g["label"] != lab:
                continue
            k += 1
            lines = textwrap.wrap(g["text"], 25)
            if lab == "seen":
                ax.text(cx, yy, str(k), color="white", fontsize=7, fontweight="bold", va="top",
                        bbox=dict(boxstyle="round,pad=0.12", fc=fp.BLUE, ec="none"))
            ax.text(cx + 0.13, yy, "\n".join(lines), fontsize=7.8, va="top", linespacing=1.15)
            yy -= 0.15 * len(lines) + 0.07
    fp.save(fig, "fig_setup_segments")


if __name__ == "__main__":
    pid = sys.argv[1] if len(sys.argv) > 1 else "2017689649_A1_P"
    p, a = load(pid)
    print(p["id"], p["x"], p["boxes"], "| borrowed:", a["x"], a.get("borrowed_from"))
    for k, v in p["captions"].items():
        print(f"  {k}: {v}")
    print("  asserted:", data.assertion(p["x"]))
    fig_items(p, a)
    fig_prompt(p)
    fig_segments(p["lccn"])
