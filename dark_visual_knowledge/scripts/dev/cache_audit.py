"""Audit the original vlm_context score cache for one model: rescore 300 random cached units alone
(batch size 1) with the attention set by DVK_ATTN, and report how often the cache disagrees by > 3
logits and how often the answer slot is degenerate (top token not Yes/No).
Units: cache records (erase*.jsonl, exist wording) whose (item, variant, cond) exist in units.jsonl.
"""
import glob, json, sys
import numpy as np
from dvk.common import config, data, YesNoScorer
from dvk.store import load_units
from extract import caption_text, render

VC = config.SCRATCH / 'outputs' / config.MODEL_SLUG
vmap = {'orig': 'orig', 'erased': 'blur', 'control': 'control'}
cache = {}
for f in sorted(glob.glob(str(VC / 'erase*.jsonl'))):
    if not (f.endswith('erase.jsonl') or '.shard' in f):
        continue
    for l in open(f):
        r = json.loads(l)
        if r.get('wording', 'exist') == 'exist' and r['variant'] in vmap:
            cache[(r['item'], vmap[r['variant']], r['cond'])] = r
U = load_units()
U = U[U.source == 'erased']
U = U[[(i, v, c) in cache for i, v, c in zip(U['item'], U.variant, U.cond)]]
rng = np.random.default_rng(0)
pick = U.iloc[rng.choice(len(U), min(300, len(U)), replace=False)]
sc = YesNoScorer()
print(config.MODEL_SLUG, 'attn', sc.model.config._attn_implementation, 'pool', len(U), flush=True)
full = {}
out = []
for _, u in pick.iterrows():
    u = u.to_dict()
    p = data.prompt_text(caption_text(u, sc.processor.tokenizer, full), u['question'])
    r = sc.score([p], [render(u)])[0]
    c = cache[(u['item'], u['variant'], u['cond'])]
    out.append(dict(uid=u['uid'], L=r['logodds'], top=r['top_token'], yn=r['top_is_yesno'], cache=c['logodds'],
                    cache_top=c.get('top_token'), cache_yn=c.get('top_is_yesno')))
    print(json.dumps(out[-1]), flush=True)
L = np.array([o['L'] for o in out]); C = np.array([o['cache'] for o in out])
big = np.abs(L - C) > 3
print(f'n={len(out)} |cache-rescored|>3: {big.mean():.3f} ({big.sum()}); sign disagreement {(np.sign(L) != np.sign(C)).mean():.3f}; '
      f'median |diff| {np.median(np.abs(L - C)):.3f}')
print(f'degenerate top token: rescored {np.mean([not o["yn"] for o in out]):.3f}; cache {np.mean([o["cache_yn"] is False for o in out]):.3f}')
