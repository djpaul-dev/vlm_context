"""Break down |L - cached vlm_context L| by source/variant/cond; list the worst units."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
from sanity import cached
from dvk.common import config
from dvk.store import load_scores
S = load_scores(config.MODEL_SLUG, 'main')
c = cached()
S['cached'] = [c.get((i, v, k)) for i, v, k in zip(S['item'], S.variant, S.cond)]
m = S.dropna(subset=['cached']).copy()
m['d'] = (m.L - m.cached).abs()
m['signflip'] = np.sign(m.L) != np.sign(m.cached)
print(m.groupby(['source', 'variant', 'cond']).agg(n=('d', 'size'), med=('d', 'median'), p95=('d', lambda x: x.quantile(.95)),
      big=('d', lambda x: (x > 3).mean()), signflip=('signflip', 'mean')).round(3).to_string())
w = m.sort_values('d', ascending=False).head(15)
print(w[['uid', 'L', 'cached', 'n_img', 'n_tokens']].to_string(index=False))
big = m[m.d > 3]
print('n_img among big vs all:', big.n_img.describe().round(0).to_dict(), m.n_img.describe().round(0).to_dict())
print('big by photo count:', big.lccn.nunique(), 'photos; top:', big.lccn.value_counts().head(5).to_dict())
