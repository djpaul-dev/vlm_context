"""Patching rescue on the push set only (caption-free L < 0, shift >= 2), so the denominator is a
real push. Needed for Gemma, whose false captions push *down* on average, which makes the
pre-registered ratio over |shift| >= 1 ill-defined. Same rescue = sum(undone)/sum(shift);
photo-clustered bootstrap (1000, seed 0). Per set x layer, split in {test, val+test}.
Writes <model>/main/layers/patch_pushset.csv."""
import numpy as np, pandas as pd
from dvk.common import OUT_ROOT, config
d = OUT_ROOT / config.MODEL_SLUG / 'main' / 'layers'
D = pd.read_csv(d / 'patch_long.csv.gz')
D = D[(D.L_none < 0) & (D['shift'] >= 2) & ~((D.source == 'erased') & (D.variant == 'orig'))]
D['lccn'] = D.item.astype(str).str.split('_').str[0]
rng = np.random.default_rng(0)
rows = []
for split, S in (('test', D[D.split == 'test']), ('val+test', D)):
    for (st, ly), G in S.groupby(['set', 'layer']):
        ph = G.lccn.unique(); gi = {p: np.where(G.lccn.values == p)[0] for p in ph}
        u, s = G.undone.values, G['shift'].values
        bs = []
        for _ in range(1000):
            k = np.concatenate([gi[p] for p in rng.choice(ph, len(ph))])
            bs.append(u[k].sum() / s[k].sum())
        rows.append(dict(split=split, set=st, layer=ly, n=len(G), rescue=u.sum() / s.sum(),
                         lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), mean_shift=s.mean()))
R = pd.DataFrame(rows)
R.to_csv(d / 'patch_pushset.csv', index=False)
print(R[R.split == 'val+test'].pivot_table(index='layer', columns='set', values='rescue').round(2).to_string())
print(R[(R.split == 'val+test')].groupby('set').n.max().to_string())
