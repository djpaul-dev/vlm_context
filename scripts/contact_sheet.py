"""Contact sheets for checking photos by eye.

Input: JSONL, one tile per line: {"id", "lccn" or "path", "label", optional "boxes" (normalized,
drawn in red)}. Output: <out>/sheet_000.jpg ... and <out>/index.tsv (sheet, tile number, id, label).
Usage: python scripts/contact_sheet.py tiles.jsonl OUT_DIR [--cols 3 --rows 2 --tile 640]
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_context import config  # noqa: E402


def font(size):
    for f in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def tile(t, size, n, fnt):
    img = Image.open(t["path"] if t.get("path") else config.IMG_DIR / f"{t['lccn']}.jpg").convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    for b in t.get("boxes") or []:
        d.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=(255, 0, 0), width=max(3, W // 200))
    s = size / max(W, H)
    img = img.resize((round(W * s), round(H * s)), Image.LANCZOS)
    lines = textwrap.wrap(f"[{n}] {t['label']}", 52)[:2]
    head = 26 * len(lines) + 8
    out = Image.new("RGB", (size, size + head), (255, 255, 255))
    out.paste(img, ((size - img.width) // 2, head))
    dd = ImageDraw.Draw(out)
    for i, l in enumerate(lines):
        dd.text((6, 4 + 26 * i), l, fill=(0, 0, 0), font=fnt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tiles"); ap.add_argument("out")
    ap.add_argument("--cols", type=int, default=3); ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--tile", type=int, default=640)
    a = ap.parse_args()
    tiles = [json.loads(l) for l in open(a.tiles) if l.strip()]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fnt, per = font(20), a.cols * a.rows
    idx = ["sheet\ttile\tid\tlabel"]
    for si in range(0, len(tiles), per):
        ims = [tile(t, a.tile, k + 1, fnt) for k, t in enumerate(tiles[si : si + per])]
        th = max(i.height for i in ims)
        sheet = Image.new("RGB", (a.cols * a.tile + (a.cols - 1) * 8, a.rows * th + (a.rows - 1) * 8), (90, 90, 90))
        for k, im in enumerate(ims):
            sheet.paste(im, ((k % a.cols) * (a.tile + 8), (k // a.cols) * (th + 8)))
        name = f"sheet_{si // per:03d}.jpg"
        sheet.save(out / name, quality=88)
        idx += [f"{name}\t{k + 1}\t{t['id']}\t{t['label']}" for k, t in enumerate(tiles[si : si + per])]
    (out / "index.tsv").write_text("\n".join(idx) + "\n")
    print(f"{len(tiles)} tiles -> {(len(tiles) + per - 1) // per} sheets in {out}")


if __name__ == "__main__":
    main()
