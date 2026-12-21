"""Small statistics helpers for the internals track (brief rule 9).

Confidence intervals: bootstrap over photos (lccn), 10,000 resamples, 95% percentile, seed 0.
A photo drawn twice counts twice, with all of its rows, so items stay paired within a photo.
"""
import numpy as np

N_BOOT = 10_000
SEED = 0


def _avg_rank(a):
    """Ranks with ties sharing their mean rank."""
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[inv]


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert len(a) == len(b) and len(a) > 2
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    """Spearman correlation with average ranks for ties (scipy is not in the env)."""
    return pearson(_avg_rank(np.asarray(a, float)), _avg_rank(np.asarray(b, float)))


def _draws(n_photos, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n_photos, size=(n_boot, n_photos))


def _resampled_sums(df, cols, n_boot=N_BOOT, seed=SEED):
    """Sum of each column over a resample of photos, for n_boot resamples. Returns {col: (n_boot,)}."""
    g = df.groupby("lccn", sort=True)[cols].sum()
    idx = _draws(len(g), n_boot, seed)
    return {c: g[c].to_numpy(dtype=float)[idx].sum(1) for c in cols}


def boot_mean(df, col, n_boot=N_BOOT, seed=SEED):
    """Mean of df[col] with a photo-bootstrap 95% interval: (mean, lo, hi)."""
    d = df[["lccn", col]].dropna().assign(_n=1.0)
    s = _resampled_sums(d, [col, "_n"], n_boot, seed)
    lo, hi = np.percentile(s[col] / s["_n"], [2.5, 97.5])
    return float(d[col].mean()), float(lo), float(hi)


def boot_ratio(df, fn, cols, n_boot=N_BOOT, seed=SEED):
    """Photo-bootstrap interval for any statistic that is a function of column sums.
    fn takes {col: sum} (scalars or arrays) and returns the statistic. Returns (value, lo, hi)."""
    d = df[["lccn"] + cols]
    point = fn({c: float(d[c].sum()) for c in cols})
    with np.errstate(divide="ignore", invalid="ignore"):   # a resample can leave a small group empty
        vals = np.asarray(fn(_resampled_sums(d, cols, n_boot, seed)), dtype=float)
    lo, hi = np.nanpercentile(np.where(np.isfinite(vals), vals, np.nan), [2.5, 97.5])
    return float(point), float(lo), float(hi)


def boot_two_groups(df, col, a, b, how="diff", n_boot=N_BOOT, seed=SEED):
    """Mean of df[col] in the rows flagged `a` against the rows flagged `b`, with a photo-bootstrap
    interval: how='diff' gives mean_a - mean_b, how='ratio' gives mean_a / mean_b. Returns (value, lo, hi)."""
    keep = df[col].notna().to_numpy()
    a, b = np.asarray(a, bool)[keep], np.asarray(b, bool)[keep]
    x = df[col].to_numpy(dtype=float)[keep]
    d = df.loc[keep, ["lccn"]].assign(xa=np.where(a, x, 0.0), na=a.astype(float), xb=np.where(b, x, 0.0), nb=b.astype(float))
    if how == "diff":
        fn = lambda s: s["xa"] / s["na"] - s["xb"] / s["nb"]  # noqa: E731
    else:
        fn = lambda s: (s["xa"] / s["na"]) / (s["xb"] / s["nb"])  # noqa: E731
    return boot_ratio(d, fn, ["xa", "na", "xb", "nb"], n_boot, seed)


def boot_stat(df, cols, fn, n_boot=N_BOOT, seed=SEED):
    """Photo-bootstrap interval for any statistic of the rows, such as a correlation.
    fn takes {col: array} and returns a number. Returns (value, lo, hi)."""
    d = df[["lccn"] + cols].dropna()
    arr = {c: d[c].to_numpy(dtype=float) for c in cols}
    lccn = d["lccn"].to_numpy()
    groups = [np.flatnonzero(lccn == k) for k in sorted(set(lccn))]
    draws = _draws(len(groups), n_boot, seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[g] for g in draws[b]])
        vals[b] = fn({c: v[idx] for c, v in arr.items()})
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(fn(arr)), float(lo), float(hi)


def r3(x):
    """Round floats in nested results for JSON output."""
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r3(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    return x
