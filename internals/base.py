"""The parts of the internals harness that need no torch: paths, the disk guard, the item loaders, DJ's
files and the map from boxes to image tokens (brief 8.4). harness.py imports everything here, so
`import harness as H` still gives H.load_items, H.control_sets and the rest.

Moved out of harness.py unchanged on 16 December, so that CPU scripts do not import torch and
transformers. New for V1: grow() and ring_sets().
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from vlm_context import config, data, extra, perturb  # noqa: E402, F401

MIN_FREE_GB = 8.0   # V1 brief section 4 (it was 5 GB for R2)
# Where this track writes. Since 14 December scratch is read-only for the project (Rach's decision,
# LOG.md): the fileset was full, so every table goes to internals/results/ and every figure to
# internals/report/, in the repo in home. The env, the model cache and DJ's data are still read from
# scratch. To switch back, set RESULTS_ROOT = config.SCRATCH / "internals".
RESULTS_ROOT = REPO / "internals"
RESULTS = RESULTS_ROOT / "results"
REPORT = REPO / "internals" / "report"
FIGS = REPORT if RESULTS_ROOT == REPO / "internals" else RESULTS_ROOT / "figs"


# ---------------------------------------------------------------- disk guard, items, DJ's files

MMLSQUOTA = "/usr/lpp/mmfs/bin/mmlsquota"   # GPFS on Insomnia; the filesystem's device name is 'insomnia'


def quota(path=None):
    """The GPFS quota that applies to `path`, in MiB: dict(blocks, limit, in_doubt), or None when it
    cannot be read. Under /insomnia001/home/<user> it is that user's quota on the home fileset; under
    /insomnia001/depts/<fileset> it is the fileset's own quota. Quota that is 'in doubt' has been
    handed out to other nodes and cannot be written here."""
    parts = Path(path or RESULTS_ROOT).resolve().parts
    if len(parts) < 4 or parts[1] != "insomnia001" or parts[2] not in ("home", "depts"):
        return None
    home = parts[2] == "home"
    try:
        out = subprocess.run([MMLSQUOTA, "-u" if home else "-j", parts[3], "--block-size", "M", "insomnia"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        f = line.split()
        if home and len(f) >= 7 and f[1] == "home" and f[2] == "USR":
            f = f[3:7]
        elif not home and len(f) >= 6 and f[1] == "FILESET":
            f = f[2:6]
        else:
            continue
        if all(v.isdigit() for v in (f[0], f[2], f[3])) and int(f[2]) > 0:
            return dict(blocks=int(f[0]), limit=int(f[2]), in_doubt=int(f[3]))
    return None


def free_gb(path=None):
    """Free space in GB where this track writes (RESULTS_ROOT unless a path is given): what df reports,
    and no more than the quota left once the part in doubt is counted as used. On 14 December df showed
    10.5 GB on scratch while every write failed with 'Disk quota exceeded': 10.2 GB of it was in doubt."""
    p = Path(path or RESULTS_ROOT)
    while not p.exists():
        p = p.parent
    g = shutil.disk_usage(p).free / 1e9
    q = quota(p)
    if q is not None:
        g = min(g, (q["limit"] - q["blocks"] - q["in_doubt"]) * 2**20 / 1e9)
    return g


def require_free_space(min_gb=MIN_FREE_GB, path=None):
    """Rach's rule, on the home quota: stop before a write if less than min_gb is free there (8 GB since V1)."""
    g = free_gb(path)
    if g < min_gb:
        raise SystemExit(f"STOP: {g:.1f} GB free for {path or RESULTS_ROOT} (df, and the quota less what is in doubt), "
                         f"under the {min_gb:g} GB limit. Tell Rach.")
    return g


def load_items():
    items = data.load_items()
    for it in items:  # as scripts/run.py does
        it["captions"]["asserted"] = data.assertion(it["x"])
    return items


def open_image(lccn):
    return Image.open(config.IMG_DIR / f"{lccn}.jpg").convert("RGB")


def item_question(it):
    return it.get("question") or data.question(it["x"])  # hard absent items store no question


def partner_id(pid):
    assert pid.endswith("_P"), pid
    return pid[:-2] + "_A"


def verdicts(name, col):
    """DJ's eye-check verdicts, used as they are: verdicts('c1', 'verdict'), verdicts('d1', 'another_x_outside')."""
    with open(REPO / "eyecheck" / f"{name}_verdicts.tsv") as f:
        return {r["id"]: r[col] for r in csv.DictReader(f, delimiter="\t")}


def dj_rows(name):
    """Rows of one of DJ's score files, e.g. dj_rows('erase.jsonl'), keyed by `key`."""
    out = {}
    with open(config.OUT_DIR / name) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


# ---------------------------------------------------------------- boxes to tokens (8.4)

def _clip(b):
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def cell_shares(boxes, rows, cols):
    """Share of each grid cell that lies inside the union of the boxes, shape (rows, cols).
    Cell (r, c) covers [c/cols, (c+1)/cols] x [r/rows, (r+1)/rows]. Exact: the plane is cut at every
    box edge and cell edge, and each piece is in or out as a whole."""
    bx = [_clip(b) for b in boxes]
    xs = np.unique(np.array([c / cols for c in range(cols + 1)] + [v for b in bx for v in (b[0], b[2])]))
    ys = np.unique(np.array([r / rows for r in range(rows + 1)] + [v for b in bx for v in (b[1], b[3])]))
    xm, ym = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    cov = np.zeros((len(ym), len(xm)), bool)
    for x0, y0, x1, y1 in bx:
        cov |= ((ym > y0) & (ym < y1))[:, None] & ((xm > x0) & (xm < x1))[None, :]
    area = cov * (np.diff(ys)[:, None] * np.diff(xs)[None, :])
    ri = np.minimum((ym * rows).astype(int), rows - 1)
    ci = np.minimum((xm * cols).astype(int), cols - 1)
    share = np.zeros((rows, cols))
    np.add.at(share, (ri[:, None], ci[None, :]), area)
    return share * rows * cols


def union_area(boxes):
    """The union's share of the whole image."""
    return float(cell_shares(boxes, 1, 1)[0, 0]) if boxes else 0.0


def box_tokens(boxes, rows, cols):
    """Image-token indices k = r * cols + c whose cell lies at least 50% inside the union of the boxes.
    If no cell reaches 50%, the one cell with the largest share. A cell at exactly 50% is in."""
    if not boxes:
        return []
    share = cell_shares(boxes, rows, cols).reshape(-1)
    keep = np.flatnonzero(share >= 0.5 - 1e-9)
    if len(keep) == 0:
        keep = np.array([int(share.argmax())])
    return [int(k) for k in keep]


def control_sets(item, rows, cols):
    """Evidence set E and the three control sets of 8.4.

    ctrl1 uses DJ's control boxes (seed '0:<id>'); ctrl2 and ctrl3 use the same function with ':c2'
    and ':c3' added to the seed. Tokens that are in E are removed. A set is valid if its size is
    between 0.8 and 1.25 times |E|. An invalid ctrl2 or ctrl3 tries ':c4' to ':c20' in turn (a suffix
    is used once); an invalid ctrl1 stays invalid and counts as missing."""
    E = box_tokens(item["boxes"], rows, cols)
    in_e = set(E)
    lo, hi = 0.8 * len(E), 1.25 * len(E)

    def make(suffix):
        seed = f"{config.SEED}:{item['id']}{suffix}"
        cb, ov = perturb.control_boxes(item["boxes"], seed=seed)
        toks = [k for k in box_tokens(cb, rows, cols) if k not in in_e]
        return dict(tokens=toks, boxes=cb, overlap=ov, seed=seed, valid=bool(E) and lo <= len(toks) <= hi)

    out = dict(evidence=E, n_evidence_tokens=len(E), n_image_tokens=rows * cols,
               box_area=union_area(item["boxes"]), ctrl1=make(""))
    spare = iter(range(4, 21))
    for name, first in (("ctrl2", ":c2"), ("ctrl3", ":c3")):
        c = make(first)
        while not c["valid"]:
            n = next(spare, None)
            if n is None:
                break
            c = make(f":c{n}")
        out[name] = c
    out["n_valid_controls"] = sum(out[c]["valid"] for c in ("ctrl1", "ctrl2", "ctrl3"))
    # why an item has no valid control set (Rach, 14 December): it stays out of D, every pass still runs
    box_sum = sum(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) for b in item["boxes"])
    if out["n_valid_controls"]:
        out["ctrl_status"] = "ok"
    elif out["box_area"] > 0.5:
        out["ctrl_status"] = "big_box"            # the boxes cover over half the image
    elif box_sum > 1.05 * out["box_area"]:
        out["ctrl_status"] = "overlapping_boxes"  # the boxes overlap each other, so same-size controls are too large
    else:
        out["ctrl_status"] = "other"
    return out


# ---------------------------------------------------------------- sets grown by one cell (V1 brief, section 3)

def grow(tokens, rows, cols):
    """The tokens and every cell that touches one of them, diagonals included."""
    out = set()
    for k in tokens:
        r, c = divmod(int(k), cols)
        out |= {rr * cols + cc for rr in range(max(0, r - 1), min(rows, r + 2)) for cc in range(max(0, c - 1), min(cols, c + 2))}
    return sorted(out)


def ring_sets(sets, rows, cols):
    """evidence_b1: E grown by one cell. ctrl1_b1: ctrl1 grown by one cell, without any token of
    evidence_b1; None when ctrl1 is not valid."""
    e1 = grow(sets["evidence"], rows, cols)
    inside = set(e1)
    c1 = [k for k in grow(sets["ctrl1"]["tokens"], rows, cols) if k not in inside] if sets["ctrl1"]["valid"] else None
    return dict(evidence_b1=e1, ctrl1_b1=c1)


def matched_items(items):
    m = extra.matched(items)
    assert len(m) == 208 and len({it["lccn"] for it in m}) == 78, (len(m), len({it["lccn"] for it in m}))
    return m
