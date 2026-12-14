"""Do image-position hidden states depend on the caption? (GPU, ~1 min)

For N natural items: run the no-caption prompt and the full-caption prompt one at a time
(batch size 1, no padding; image tokens sit at the same absolute positions in both), and once more
the no-caption prompt inside a padded batch together with the captioned one (numerical-noise
reference). Reports, per layer, max relative L2 difference over image tokens.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import DVK, OUT_ROOT, Runner, config, data  # noqa: E402
from extract import load_units, render  # noqa: E402


@torch.inference_mode()
def img_states(R, prompts, imgs):
    inputs, pos = R.build(prompts, imgs)
    store = []
    hooks = [l.register_forward_hook(lambda m, a, o: store.append(o[0] if isinstance(o, tuple) else o)) for l in R.layers]
    try:
        R.model.model(**inputs)
    finally:
        for h in hooks:
            h.remove()
    return [torch.stack([s[b, pos[b]["img"]].float() for s in store]) for b in range(len(prompts))]  # (layers, n_img, H)


def rel(a, b):
    """Per layer: ||A - B||_F / ||A||_F over all image tokens (robust to low-norm tokens)."""
    return ((a - b).flatten(1).norm(dim=-1) / a.flatten(1).norm(dim=-1).clamp_min(1e-6))


def main():
    import os
    us = load_units(DVK / "data" / "units.jsonl", ["natural_named"], 6)
    by = {(u["item"], u["cond"]): u for u in us}
    fp32 = os.environ.get("DVK_FP32") == "1"
    if fp32:
        import vlm_context.model as vm
        _orig = vm.YesNoScorer.__init__
        def init(self, *a, **k):
            k["dtype"] = torch.float32
            _orig(self, *a, **k)
        vm.YesNoScorer.__init__ = init
        import dvk.common as dc
        dc.YesNoScorer = vm.YesNoScorer
    R = Runner()
    res = []
    for item in dict.fromkeys(u["item"] for u in us):
        u0, u1 = by[(item, "none")], by[(item, "full")]
        img = render(u0)
        p0 = data.prompt_text("", u0["question"])
        p1 = data.prompt_text(u1["caption"], u1["question"])
        a0 = img_states(R, [p0], [img])[0]
        a1 = img_states(R, [p1], [img])[0]
        a0b, _ = img_states(R, [p0, p1], [img, img])
        # control: same length class, different later text (another object in the question)
        p2 = data.prompt_text("", data.question("a red bicycle"))
        a2 = img_states(R, [p2], [img])[0]
        a0r = img_states(R, [p0], [img])[0]  # exact rerun
        res.append(dict(item=item, caption_vs_none=rel(a0, a1).tolist(), other_question=rel(a0, a2).tolist(),
                        padded_batch=rel(a0, a0b).tolist(), rerun=rel(a0, a0r).tolist()))
        r = res[-1]
        print(item, " ".join(f"{k}: max {max(r[k]):.1e} last {r[k][-1]:.1e}" for k in
                             ("caption_vs_none", "other_question", "padded_batch", "rerun")), flush=True)
    (OUT_ROOT / config.MODEL_SLUG).mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / config.MODEL_SLUG / ("invariance_fp32.json" if fp32 else "invariance.json")
    json.dump(res, open(out, "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
