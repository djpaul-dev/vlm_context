"""GPU sanity checks before the real run:
1. CUDA visible, model loads, Yes/No are single tokens.
2. Our fp32 log-odds agree with the model's own logits.
3. Batched (left-padded) scores match one-at-a-time scores.
4. Print a few real answers so you can eyeball them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from vlm_context import config, data  # noqa: E402
from vlm_context.model import YesNoScorer  # noqa: E402
from PIL import Image  # noqa: E402

print("model", config.MODEL_ID, "| torch", torch.__version__, "cuda", torch.cuda.is_available(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
import transformers; print("transformers", transformers.__version__)  # noqa: E401,E702

s = YesNoScorer()
print("yes ids", s.yes_ids, "no ids", s.no_ids)
items = [it for it in data.load_items()][:6]
imgs = [Image.open(config.IMG_DIR / f"{it['lccn']}.jpg").convert("RGB") for it in items]
prompts = [data.prompt_text(it["captions"]["visual"] or "", it["question"]) for it in items]
for w in config.WORDINGS:
    print(f"wording {w:14s}", data.question(items[0]["x"], w))
print("\n--- rendered prompt ---\n" + s.render(prompts[0]) + "\n-----------------------")

# 2. agreement with the full model forward
with torch.inference_mode():
    h, inputs = s.final_hidden(prompts[:2], imgs[:2])
    ref = s.model(**inputs).logits[:, -1, :].float()
ours = h.to(s.W.device) @ s.W.T
if s.softcap:  # model logits are soft-capped; compare like with like
    ours = s.softcap * torch.tanh(ours / s.softcap)
print("softcap:", s.softcap)
ref = ref.to(ours.device)
for i in range(2):
    a = (ours[i, s.yes_ids["Yes"]] - ours[i, s.no_ids["No"]]).item()
    b = (ref[i, s.yes_ids["Yes"]] - ref[i, s.no_ids["No"]]).item()
    print(f"ours={a:.3f} model_logits={b:.3f}")
    assert abs(a - b) < 0.5, "fp32 head disagrees with model logits"

# 3. batch vs single
batch = s.score(prompts, imgs)
single = [s.score([p], [im])[0] for p, im in zip(prompts, imgs)]
for it, bt, sg in zip(items, batch, single):
    print(f"{it['kind']:7s} {it['question'][:60]:60s} batch={bt['logodds']:+.2f} single={sg['logodds']:+.2f} "
          f"capped={bt['logodds_capped']:+.2f} top={bt['top_token']!r}")
    assert abs(bt["logodds"] - sg["logodds"]) < 0.5, "batched != single: padding problem"

# 4. text-only works
print("text-only:", s.score(prompts[:2], None))
print("SMOKE OK")
