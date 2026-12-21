"""Which release of each package was the newest one on PyPI at a given date?

DJ's env was built with unpinned `pip install` (slurm/00_setup_env.sh), so his versions are
"whatever was newest that day". This script reproduces that choice for a cutoff date and writes a
pip constraints file. Standard library only, so it runs with the base anaconda Python.

  python internals/scripts/pypi_asof.py --cutoff 2026-12-06T12:00:00 --python 3.11 \
      --out internals/constraints.txt  pkg1 pkg2 ...
  python internals/scripts/pypi_asof.py --freeze internals/env_freeze.txt --cutoff ...   # audit an env

A release counts if it is a final release (no a/b/rc/dev), not yanked, has a file whose
`requires_python` admits the target Python, and its first file was uploaded before the cutoff.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone


def fetch(pkg, tries=8):
    url = f"https://pypi.org/pypi/{pkg}/json"
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except Exception as e:  # compute-node DNS is flaky
            print(f"  retry {a + 1} {pkg}: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr, flush=True)
            time.sleep(5 * (a + 1))
    raise SystemExit(f"could not fetch {pkg}")


def vkey(v):
    """Sort key for final releases like 5.27.0 or 2.9.1.post1; None for pre/dev releases."""
    m = re.fullmatch(r"(\d+(?:\.\d+)*)(?:\.post(\d+))?", v)
    if not m:
        return None
    return tuple(int(x) for x in m.group(1).split(".")), int(m.group(2) or 0)


def py_ok(spec, py):
    """Minimal requires_python check: handles the >=, <, !=, ==x.* clauses PyPI files use."""
    if not spec:
        return True
    pad = lambda t: tuple(t) + (0,) * (3 - len(t))  # 3.11 and 3.11.0 must compare equal
    raw = tuple(int(x) for x in py.split("."))
    pv = pad(raw)
    for clause in spec.split(","):
        clause = clause.strip()
        m = re.fullmatch(r"(>=|<=|>|<|==|!=|~=)\s*([\d.]+?)(\.\*)?", clause)
        if not m:
            continue
        op, rawver, star = m.group(1), tuple(int(x) for x in m.group(2).split(".") if x), m.group(3)
        ver = pad(rawver)
        a, b = raw[: len(rawver)], rawver  # prefix match, for the ==x.* and !=x.* forms
        if op == ">=" and not pv >= ver: return False
        if op == ">" and not pv > ver: return False
        if op == "<=" and not pv <= ver: return False
        if op == "<" and not pv < ver: return False
        if op == "==" and (a != b if star else pv != ver): return False
        if op == "!=" and (a == b if star else pv == ver): return False
        if op == "~=" and not (pv >= ver and a[:-1] == b[:-1]): return False
    return True


def releases(pkg, py):
    """[(version, first upload time)] for usable final releases, oldest first."""
    out = []
    for v, files in fetch(pkg)["releases"].items():
        k = vkey(v)
        files = [f for f in files if not f.get("yanked") and py_ok(f.get("requires_python"), py)]
        if k is None or not files:
            continue
        t = min(datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00")) for f in files)
        out.append((k, v, t))
    return [(v, t) for _, v, t in sorted(out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packages", nargs="*")
    ap.add_argument("--cutoff", required=True, help="ISO time, UTC, e.g. 2026-12-06T12:00:00")
    ap.add_argument("--python", default="3.11")
    ap.add_argument("--out", default="", help="write a pip constraints file here")
    ap.add_argument("--freeze", default="", help="audit a `pip freeze` file: list packages newer than the cutoff")
    ap.add_argument("--show", type=int, default=6, help="how many recent releases to print per package")
    args = ap.parse_args()
    cutoff = datetime.fromisoformat(args.cutoff).replace(tzinfo=timezone.utc)

    if args.freeze:
        newer, checked = [], 0
        for line in open(args.freeze):
            m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s+]+)(\+\S+)?", line.strip())
            if not m:
                continue
            pkg, ver = m.group(1), m.group(2)
            try:
                rel = dict(releases(pkg, args.python))
            except SystemExit:
                print(f"{pkg}=={ver}: not on PyPI"); continue
            checked += 1
            t = rel.get(ver)
            if t is None or t >= cutoff:
                newer.append((pkg, ver, t))
        print(f"checked {checked} packages against cutoff {cutoff.isoformat()}")
        for pkg, ver, t in newer:
            print(f"  NEWER THAN CUTOFF (or unknown): {pkg}=={ver} uploaded {t}")
        print("all installed versions predate the cutoff" if not newer else f"{len(newer)} packages postdate the cutoff")
        return

    pins = []
    for pkg in args.packages:
        rel = releases(pkg, args.python)
        before = [(v, t) for v, t in rel if t < cutoff]
        pick = before[-1] if before else None
        print(f"{pkg}: as of {cutoff.date()} -> {pick[0] if pick else 'NONE'}"
              f"   (latest now: {rel[-1][0] if rel else 'NONE'})")
        for v, t in rel[-args.show:]:
            mark = "   <-- pick" if pick and v == pick[0] else ("   (after cutoff)" if t >= cutoff else "")
            print(f"    {v:<16} {t:%Y-%m-%d %H:%M} UTC{mark}")
        if pick:
            pins.append(f"{pkg}=={pick[0]}")
    if args.out:
        with open(args.out, "w") as f:
            f.write(f"# Newest final releases on PyPI before {cutoff.isoformat()} for Python {args.python}.\n"
                    f"# Written by internals/scripts/pypi_asof.py. Used as: pip install -c <this file> ...\n")
            f.write("\n".join(pins) + "\n")
        print(f"wrote {args.out} ({len(pins)} pins)")


if __name__ == "__main__":
    main()
