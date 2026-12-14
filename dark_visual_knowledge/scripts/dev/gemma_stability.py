"""Is Gemma-4 scoring numerically stable? Rescore units alone, twice, under one setting.
Usage: gemma_stability.py <attn: sdpa|eager> <dtype: bf16|fp32>
Units: the 30 worst cache disagreements from the bs1 check (logs/dvk-bs1-14393755.out) + 10 others.
"""
import json, sys
import torch
import transformers
from vlm_context import model as vm
attn, dt = sys.argv[1], sys.argv[2]
_orig = transformers.AutoModelForImageTextToText.from_pretrained


class _A:
    @staticmethod
    def from_pretrained(*a, **k):
        return _orig(*a, attn_implementation=attn, **k)


vm.AutoModelForImageTextToText = _A
from dvk.common import config, data  # noqa: E402
from dvk.store import load_units  # noqa: E402
from extract import caption_text, render  # noqa: E402

rows = [json.loads(l) for l in open('logs/dvk-bs1-14393755.out') if l.startswith('{')][:40]
U = load_units().set_index('uid')
sc = vm.YesNoScorer(dtype=torch.float32 if dt == 'fp32' else torch.bfloat16)
print('attn', sc.model.config._attn_implementation, 'dtype', sc.model.dtype, flush=True)
full = {r['item']: r['caption'] for _, r in U[U.cond == 'full'].reset_index().iterrows()}
for r in rows:
    u = U.loc[r['uid']].to_dict(); u['uid'] = r['uid']
    p = data.prompt_text(caption_text(u, sc.processor.tokenizer, full), u['question'])
    img = render(u)
    a = sc.score([p], [img])[0]; b = sc.score([p], [img])[0]
    print(json.dumps(dict(uid=r['uid'], mine=r['L_mine'], cache=r['L_cache'], bs1_prev=r['L_bs1'], padded_prev=r['L_padded'],
                          L1=a['logodds'], L2=b['logodds'], top=a['top_token'], z_yes=a['z_yes'], z_no=a['z_no'])), flush=True)
