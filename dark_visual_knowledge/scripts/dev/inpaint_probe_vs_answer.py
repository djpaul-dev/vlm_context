"""On clean inpaints (caption-free), does the probe's 'present' call agree with the model's own answer?"""
import json, sys, numpy as np, pandas as pd, torch
from dvk.common import OUT_ROOT, config
from dvk.store import load_scores, load_acts
d = OUT_ROOT / config.MODEL_SLUG / 'main' / 'readout'
S = load_scores(config.MODEL_SLUG, 'main')
inp = S[(S.variant == 'inpaint') & (S.cond == 'none')].copy()
inp['clean_v'] = ~inp.inp_fail.fillna(False).astype(bool) & (inp.d1 != 'yes')
hl = json.load(open(d / 'headline.json')); g, l = hl['group'], hl['layer']
P = torch.load(d / 'probes.pt')[f'{g}:{l}']; thr = json.load(open(d / 'thresholds.json'))[f'{g}:{l}']
A = load_acts(config.MODEL_SLUG, 'main', groups=(g,), uids=set(inp.uid))[g]
X = torch.stack([A[u][l] for u in inp.uid]).float()
inp['score'] = (((X - P['mu']) / P['sd']) @ P['w'] + P['b']).numpy()
inp['probe_present'] = inp.score >= thr
inp['model_yes'] = inp.L > 0
for nm, s in [('clean', inp[inp.clean_v]), ('failed/still visible', inp[~inp.clean_v])]:
    print(nm, 'n', len(s), 'probe present %.3f' % s.probe_present.mean(), 'model yes %.3f' % s.model_yes.mean(),
          'agree %.3f' % (s.probe_present == s.model_yes).mean(), 'corr(score, L) %.3f' % np.corrcoef(s.score, s.L)[0, 1])
    print(pd.crosstab(s.probe_present, s.model_yes))
