"""Qwen3-VL yes/no scorer that returns LOG-ODDS, not p(yes).

For the first answer token we take the final hidden state h and compute logits in float32:
    z = h @ W_lm_head^T
    logodds     = logsumexp(z[yes variants]) - logsumexp(z[no variants])
    raw_logodds = z["Yes"] - z["No"]
p(yes) saturates at 1.00 once |logodds| > ~7, so we never go through probabilities.

Gemma applies a final logit soft-cap, z_capped = c * tanh(z / c) with c = 30, before its softmax.
That squashes large differences the same way p(yes) does. We therefore report
    logodds         from the PRE-cap logits (primary: does not saturate; same sign as the model's choice)
    logodds_capped  from the capped logits (what the model's own softmax sees)
For models without a soft-cap (Qwen) the two are identical.
"""
import os

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from . import config

YES = ["Yes", "yes", "YES"]
NO = ["No", "no", "NO"]


class YesNoScorer:
    def __init__(self, model_id=config.MODEL_ID, device="cuda", dtype=torch.bfloat16):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"  # last position = answer slot for all rows
        # Big models (Gemma-31B) are split across all visible GPUs; small ones go on one.
        multi = torch.cuda.device_count() > 1 or os.environ.get("CAPSWAY_DEVICE_MAP") == "auto"
        kw = dict(device_map="auto") if multi else {}
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, **kw)
        except TypeError:  # older transformers
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype, **kw)
        if not multi:
            self.model.to(device)
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device  # inputs go where embeddings live
        tc = self.model.config.get_text_config()
        self.softcap = getattr(tc, "final_logit_softcapping", None)
        tok = self.processor.tokenizer

        def ids(words):
            out = {}
            for w in words:
                t = tok.encode(w, add_special_tokens=False)
                if len(t) == 1:
                    out[w] = t[0]
            return out

        self.yes_ids, self.no_ids = ids(YES), ids(NO)
        assert "Yes" in self.yes_ids and "No" in self.no_ids, (self.yes_ids, self.no_ids)
        self.W = self.model.get_output_embeddings().weight.detach().float()  # (vocab, hidden) fp32 copy

    def _messages(self, prompt, has_image):
        user = ([{"type": "image"}] if has_image else []) + [{"type": "text", "text": prompt}]
        return [
            {"role": "system", "content": [{"type": "text", "text": config.SYSTEM_PROMPT}]},
            {"role": "user", "content": user},
        ]

    def render(self, prompt, has_image=True):
        return self.processor.apply_chat_template(
            self._messages(prompt, has_image), tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def final_hidden(self, prompts, images=None):
        has_image = images is not None
        texts = [self.render(p, has_image) for p in prompts]
        kw = dict(text=texts, padding=True, return_tensors="pt")
        if has_image:
            kw["images"] = [[im] for im in images]  # one image per prompt (nested: Gemma needs it)
        inputs = self.processor(**kw).to(self.device)
        out = self.model.model(**inputs)  # backbone only; final norm already applied
        return out.last_hidden_state[:, -1, :].float(), inputs

    @torch.inference_mode()
    def score(self, prompts, images=None):
        """prompts: list[str]; images: list[PIL.Image] (one per prompt) or None for text-only."""
        h, _ = self.final_hidden(prompts, images)
        z = h.to(self.W.device) @ self.W.T
        yi, ni = list(self.yes_ids.values()), list(self.no_ids.values())
        lo = torch.logsumexp(z[:, yi], -1) - torch.logsumexp(z[:, ni], -1)
        zc = self.softcap * torch.tanh(z / self.softcap) if self.softcap else z
        lo_c = torch.logsumexp(zc[:, yi], -1) - torch.logsumexp(zc[:, ni], -1)
        raw = z[:, self.yes_ids["Yes"]] - z[:, self.no_ids["No"]]
        top = z.argmax(-1).tolist()
        yesno = set(self.yes_ids.values()) | set(self.no_ids.values())
        tok = self.processor.tokenizer
        return [
            dict(logodds=round(lo[i].item(), 4), logodds_capped=round(lo_c[i].item(), 4),
                 raw_logodds=round(raw[i].item(), 4),
                 z_yes=round(z[i, self.yes_ids["Yes"]].item(), 4),
                 z_no=round(z[i, self.no_ids["No"]].item(), 4),
                 top_token=tok.decode([top[i]]), top_is_yesno=top[i] in yesno)
            for i in range(len(prompts))
        ]
