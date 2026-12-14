"""Probes (torch logistic regression), AUC, photo-clustered bootstrap."""
import numpy as np
import torch

SEED = 0


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, int)
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks); ranks = (sums / cnt)[inv]
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


class Probe:
    """Standardize, then L2-regularized logistic regression fitted with LBFGS (full batch)."""

    def __init__(self, lam=1e-2, iters=200):
        self.lam, self.iters = lam, iters

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.float32)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-4
        Z = (X - self.mu) / self.sd
        torch.manual_seed(SEED)
        w = torch.zeros(Z.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=self.iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + self.lam * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    def score(self, X):
        Z = (torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd
        return (Z @ self.w + self.b).numpy()


def boot_ci(df, stat, cluster="lccn", n=1000, seed=SEED):
    """stat(df) -> float; resample clusters with replacement. Returns (est, lo, hi)."""
    est = stat(df)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    if len(keys) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    import pandas as pd
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        v = stat(pd.concat([groups[keys[i]] for i in pick], ignore_index=True))
        if v == v:
            vals.append(v)
    if not vals:
        return est, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)
