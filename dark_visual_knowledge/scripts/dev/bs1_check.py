"""Batch-size-1 rescoring: does batched extraction agree with unpadded single-prompt scoring?
Picks the 30 units that disagree most with the vlm_context cache (if any) + 30 random (seed 0),
scores each alone, and also in a padded batch with a long-caption unit of the same photo.
"""
import json, sys
import numpy as np
sys.path.insert(0, 'scripts')
from sanity import cached
from dvk.common import OUT_ROOT, Runner, config, data
from dvk.store import load_scores
from extract import caption_text, render

S = load_scores(config.MODEL_SLUG, 'main')
S = S[S.source.isin(['erased', 'constructed', 'natural_named'])]
c = cached()
S['cached'] = [c.get((i, v, k)) for i, v, k in zip(S['item'], S.variant, S.cond)]
rng = np.random.default_rng(0)
pick = []
m = S.dropna(subset=['cached'])
if len(m):
    pick += list(m.assign(d=(m.L - m.cached).abs()).sort_values('d', ascending=False).uid[:30])
pick += list(rng.choice(S.uid.values, 60 - len(pick), replace=False))
R = Runner()
full = {r['item']: r['caption'] for _, r in S[S.cond == 'full'].iterrows()}
key = S.set_index('uid')
out = []
for u in pick:
    r = key.loc[u].to_dict(); r['uid'] = u
    p = data.prompt_text(caption_text(r, R.tok, full), r['question'])
    img = render(r)
    L1 = R.scorer.score([p], [img])[0]['logodds']
    # padded batch: same image, plus a long-caption prompt in the same batch
    long = data.prompt_text('word ' * 120, r['question'])
    Lb = R.scorer.score([p, long], [img, img])[0]['logodds']
    out.append(dict(uid=u, L_mine=r['L'], L_cache=r.get('cached'), L_bs1=L1, L_padded=Lb))
    print(json.dumps(out[-1]), flush=True)
a = np.array([[o['L_mine'], o['L_bs1'], o['L_padded']] for o in out])
print('|mine - bs1| median %.3f max %.3f; |padded - bs1| median %.3f max %.3f' % (
    np.median(abs(a[:, 0] - a[:, 1])), abs(a[:, 0] - a[:, 1]).max(), np.median(abs(a[:, 2] - a[:, 1])), abs(a[:, 2] - a[:, 1]).max()))
cc = [o for o in out if o['L_cache'] == o['L_cache'] and o['L_cache'] is not None]
if cc:
    b = np.array([[o['L_cache'], o['L_bs1']] for o in cc])
    print('|cache - bs1| median %.3f max %.3f (n=%d)' % (np.median(abs(b[:, 0] - b[:, 1])), abs(b[:, 0] - b[:, 1]).max(), len(cc)))
