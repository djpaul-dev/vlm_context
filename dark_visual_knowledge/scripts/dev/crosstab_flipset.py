"""B3 on the flip set only (push items with L1_base > 0), where "rescued" cannot be satisfied by an
item that was never flipped. Rescued = arm brings L1 below 0 (text arms) or the patch flag
(>= 50% of the shift undone). Photo-clustered bootstrap CIs (1000, seed 0) on rates and on dark - lost."""
import sys, numpy as np, pandas as pd
from dvk.common import OUT_ROOT, config
d = OUT_ROOT / config.MODEL_SLUG / 'main' / 'rescue'
I = pd.read_csv(d / 'crosstab_items.csv')
F = I[(I.push == True) & (I.L1_base > 0) & I.call.isin(['dark', 'lost'])].copy()  # noqa: E712
F['flip_instr'] = F.L1_instr < 0
F['flip_see'] = F.L1_see < 0
cols = ['flip_instr', 'flip_see'] + [c for c in I.columns if c.startswith('res_patch')]
rng = np.random.default_rng(0)
photos = F.lccn.unique()
idx = {p: np.where(F.lccn.values == p)[0] for p in photos}
rows = []
for c in cols:
    G = F.dropna(subset=[c])
    if not len(G):
        continue
    v = G[c].astype(float).values; dk = (G.call == 'dark').values
    gidx = {p: np.where(G.lccn.values == p)[0] for p in G.lccn.unique()}
    ph = list(gidx)
    bs = []
    for _ in range(1000):
        s = np.concatenate([gidx[p] for p in rng.choice(ph, len(ph))])
        a, b = v[s][dk[s]], v[s][~dk[s]]
        bs.append((a.mean() if len(a) else np.nan, b.mean() if len(b) else np.nan))
    bs = np.array(bs); diff = bs[:, 0] - bs[:, 1]
    rows.append(dict(arm=c, n_dark=int(dk.sum()), rate_dark=v[dk].mean(), n_lost=int((~dk).sum()), rate_lost=v[~dk].mean(),
                     diff=v[dk].mean() - v[~dk].mean(), lo=np.nanquantile(diff, .025), hi=np.nanquantile(diff, .975)))
R = pd.DataFrame(rows)
R.to_csv(d / 'crosstab_flipset.csv', index=False)
print(R.round(3).to_string(index=False))
