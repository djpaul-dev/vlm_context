"""Image edits: Gaussian-blur erasure, random-box control, occlusion cells, AnswerMap bands.

Boxes are normalized [x0, y0, x1, y1] relative to the whole image.
"""
import random

from PIL import Image, ImageFilter

BLUR_STRENGTH = 0.2   # blur radius = this x longest side of the blurred region
MIN_RADIUS = 8        # px
BAND_LONG_SIDE = 512  # AnswerMap probe size (paper: 512 px long side)


def to_px(box, W, H):
    x0, y0, x1, y1 = box
    x0, x1 = sorted((max(0, min(W, round(x0 * W))), max(0, min(W, round(x1 * W)))))
    y0, y1 = sorted((max(0, min(H, round(y0 * H))), max(0, min(H, round(y1 * H)))))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def blur_boxes(img: Image.Image, boxes, strength=BLUR_STRENGTH, min_radius=MIN_RADIUS):
    """Replace each box with a heavily Gaussian-blurred copy of itself (edges taken from the
    whole-image blur, so there is no dark/padded border)."""
    W, H = img.size
    out = img.copy()
    for b in boxes:
        x0, y0, x1, y1 = to_px(b, W, H)
        r = max(min_radius, strength * max(x1 - x0, y1 - y0))
        blurred = img.filter(ImageFilter.GaussianBlur(r))
        out.paste(blurred.crop((x0, y0, x1, y1)), (x0, y0))
    return out


def global_blur(img: Image.Image, level):
    """Whole image blurred with radius = level x long side; level 'grey' = blank grey image."""
    if level == "grey":
        return Image.new("RGB", img.size, (128, 128, 128))
    if not level:
        return img
    return img.filter(ImageFilter.GaussianBlur(level * max(img.size)))


def grey_boxes(img: Image.Image, boxes, color=(128, 128, 128)):
    """Fill each box with flat grey."""
    W, H = img.size
    out = img.copy()
    for b in boxes:
        out.paste(color, to_px(b, W, H))
    return out


def _overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def control_boxes(boxes, seed, tries=500):
    """Same-size boxes at random spots that avoid the target boxes. Returns (boxes, overlap),
    where overlap = area of control boxes still covering the target / control area."""
    rng = random.Random(seed)
    placed, total_ov, total_area = [], 0.0, 0.0
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        best, best_ov = None, None
        for _ in range(tries):
            x0, y0 = rng.uniform(0, 1 - w), rng.uniform(0, 1 - h)
            c = [x0, y0, x0 + w, y0 + h]
            ov = sum(_overlap(c, t) for t in boxes) + sum(_overlap(c, p) for p in placed)
            if best is None or ov < best_ov:
                best, best_ov = c, ov
            if ov == 0:
                break
        placed.append([round(v, 4) for v in best])
        total_ov += sum(_overlap(best, t) for t in boxes)
        total_area += w * h
    return placed, (total_ov / total_area if total_area else 0.0)


def cell_box(G, i, j):
    return [j / G, i / G, (j + 1) / G, (i + 1) / G]


def band(img: Image.Image, K, idx, axis, long_side=BAND_LONG_SIDE):
    """Row (axis='row') or column (axis='col') strip idx of K, resized to long_side."""
    W, H = img.size
    if axis == "row":
        crop = img.crop((0, round(idx * H / K), W, round((idx + 1) * H / K)))
    else:
        crop = img.crop((round(idx * W / K), 0, round((idx + 1) * W / K), H))
    w, h = crop.size
    s = long_side / max(w, h)
    return crop.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
