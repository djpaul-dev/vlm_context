"""How much does SDPA corruption in the original vlm_context cache move yes-rates (L > 0)?
Per (source, variant, cond): yes-rate under the cache vs under this run (eager), and the
counts of units where only one of them says yes."""
import sys, numpy as np
sys.path.insert(0, 'scripts')
from sanity import cached
from dvk.common import config
from dvk.store import load_scores
S = load_scores(config.MODEL_SLUG, 'main')
c = cached()
S['cached'] = [c.get((i, v, k)) for i, v, k in zip(S['item'], S.variant, S.cond)]
m = S.dropna(subset=['cached']).copy()
m['yes_new'] = m.L > 0
m['yes_cache'] = m.cached > 0
m['big'] = (m.L - m.cached).abs() > 3
g = m.groupby(['source', 'variant', 'cond'])
out = g.agg(n=('L', 'size'), yes_cache=('yes_cache', 'mean'), yes_eager=('yes_new', 'mean'),
            only_cache_yes=('yes_cache', lambda x: int((x & ~m.loc[x.index, 'yes_new']).sum())),
            only_eager_yes=('yes_new', lambda x: int((x & ~m.loc[x.index, 'yes_cache']).sum())),
            big=('big', 'sum'), mean_L_cache=('cached', 'mean'), mean_L_eager=('L', 'mean'))
print(out.round(3).to_string())
print('ALL n', len(m), 'big', int(m.big.sum()), f'{m.big.mean():.3f}')
