"""Shared helpers: load the vlm_context scorer, find token positions, capture and patch hidden states.

Everything reuses ~/vlm_context/src/vlm_context unchanged (prompt, system prompt, log-odds L).

Prompt layout (same as vlm_context): [system] [user: <image> "Caption: ...\\nQuestion: ..."] [assistant].
The image comes BEFORE the caption, and both model families are causal over text, so the hidden
states at image positions cannot depend on the caption. `check_image_invariance` tests this.

Positions recorded for each row (indices into the padded sequence):
  img      all image-placeholder tokens
  box      image tokens whose patch overlaps the object's boxes (Qwen only: grid known)
  suffix   "Question: ... ?" plus the chat-template tail up to the answer slot (identical text in
           every caption condition, so it can be aligned between runs)
  x        the tokens of X inside the question
  last     the answer slot (last position)
"""
import os
import sys
from pathlib import Path

import torch

VLMCTX = Path(os.environ.get("VLMCTX_REPO", Path.home() / "vlm_context"))
sys.path.insert(0, str(VLMCTX / "src"))
from vlm_context import config, data, extra  # noqa: E402,F401
from vlm_context import model as _vm  # noqa: E402
from vlm_context.model import YesNoScorer  # noqa: E402

# DVK_ATTN=eager loads the model with eager attention. Gemma-4 under SDPA returns degenerate outputs
# (answer-slot top token 'thought'/'e'/'-', L near 0) on some inputs, in bf16 and fp32, batched or
# not; eager is stable (LOG.md, 2026-12-13). The vlm_context code is not changed: the loader is
# wrapped here.
ATTN = os.environ.get("DVK_ATTN", "")
if ATTN:
    _Auto = _vm.AutoModelForImageTextToText

    class _AttnAuto:
        @staticmethod
        def from_pretrained(*a, **k):
            k.setdefault("attn_implementation", ATTN)
            return _Auto.from_pretrained(*a, **k)

    _vm.AutoModelForImageTextToText = _AttnAuto

DVK = Path(__file__).resolve().parents[2]
OUT_ROOT = Path(os.environ.get("DVK_OUT", config.SCRATCH / "dvk_outputs"))
# Write root for outputs added after 2026-12-16: the free fileset is over the per-user quota
# (writes > a few KB fail), so new outputs go to home. Existing outputs are still read from OUT_ROOT.
W_ROOT = Path(os.environ.get("DVK_OUT_W", DVK / "runs"))


def decoder_layers(model):
    lm = model.model.language_model
    return lm.layers, lm.norm


class Runner:
    def __init__(self, model_id=None):
        self.scorer = YesNoScorer(model_id or config.MODEL_ID)
        self.model = self.scorer.model
        self.proc = self.scorer.processor
        self.tok = self.proc.tokenizer
        self.layers, self.norm = decoder_layers(self.model)
        self.n_layers = len(self.layers)
        cfg = self.model.config
        self.image_token_id = getattr(cfg, "image_token_id", None)
        self.yi = list(self.scorer.yes_ids.values())
        self.ni = list(self.scorer.no_ids.values())
        self.W = self.scorer.W  # fp32 (vocab, hidden)
        self.Wyn = self.W[self.yi + self.ni]  # only the rows L needs
        self.is_qwen = "qwen" in type(self.model).__name__.lower()

    # ---------- inputs and positions ----------
    def build(self, prompts, images):
        has_image = images is not None
        texts = [self.scorer.render(p, has_image) for p in prompts]
        kw = dict(text=texts, padding=True, return_tensors="pt")
        if has_image:
            kw["images"] = [[im] for im in images]
        inputs = self.proc(**kw).to(self.scorer.device)
        ids = inputs["input_ids"]
        T = ids.shape[1]
        pos = []
        for b, t in enumerate(texts):
            k = t.rfind("Question:")
            tail = t[k:]
            tail_ids = self.tok(tail, add_special_tokens=False)["input_ids"]
            n = len(tail_ids)
            assert ids[b, T - n:].tolist() == tail_ids, "suffix tokenization mismatch"
            q = prompts[b][prompts[b].rfind("Question:"):]
            row = dict(suffix=list(range(T - n, T)), last=T - 1)
            row["x"] = self._x_span(q, T - n)
            if has_image:
                row["img"] = (ids[b] == self.image_token_id).nonzero().flatten().tolist()
            pos.append(row)
        return inputs, pos

    def _x_span(self, q, start):
        """Token positions of X in 'Question: Is there a X in this image?' (exist wording)."""
        i0 = q.find(" there ") + len(" there")
        i1 = q.rfind(" in this image?")
        a = len(self.tok(q[:i0], add_special_tokens=False)["input_ids"])
        b = len(self.tok(q[:i1], add_special_tokens=False)["input_ids"])
        return list(range(start + a, start + max(b, a + 1)))

    def box_positions(self, inputs, pos, boxes_per_row):
        """Qwen: image tokens form an (h/2) x (w/2) raster after the 2x2 merge."""
        if not self.is_qwen or "image_grid_thw" not in inputs:
            return
        grid = inputs["image_grid_thw"].tolist()
        for b, (row, boxes) in enumerate(zip(pos, boxes_per_row)):
            if not boxes or "img" not in row:
                row["box"] = []
                continue
            _, h, w = grid[b]
            gh, gw = h // 2, w // 2
            assert gh * gw == len(row["img"]), (gh, gw, len(row["img"]))
            sel = set()
            for x0, y0, x1, y1 in boxes:
                for r in range(int(y0 * gh), max(int(y0 * gh) + 1, min(gh, int(-(-y1 * gh // 1))))):
                    for c in range(int(x0 * gw), max(int(x0 * gw) + 1, min(gw, int(-(-x1 * gw // 1))))):
                        sel.add(r * gw + c)
            row["box"] = [row["img"][i] for i in sorted(sel)]

    # ---------- readout ----------
    def lens_L(self, h):
        """Logit-lens L from residual states h (..., hidden): final norm, then yes/no rows of W."""
        z = self.norm(h.to(self.norm.weight.dtype)).float() @ self.Wyn.T.to(h.device)
        ny = len(self.yi)
        return torch.logsumexp(z[..., :ny], -1) - torch.logsumexp(z[..., ny:], -1)

    @torch.inference_mode()
    def forward_capture(self, inputs, pos, groups, layer_ids=None, patch=None):
        """One forward. groups: names of position sets to mean-pool and keep, per layer.
        Returns dict name -> (B, n_kept_layers, hidden) bf16 on CPU, plus 'lensL' (B, n_layers)
        and 'L' (B,) from the real head.  patch: optional fn(layer_idx, out_tensor) -> None that
        edits the layer output in place."""
        layer_ids = list(range(self.n_layers)) if layer_ids is None else layer_ids
        keep = set(layer_ids)
        caps = {g: [None] * self.n_layers for g in groups}
        lens = [None] * self.n_layers
        hooks = []

        def mk(li):
            def hook(mod, args, out):
                t = out[0] if isinstance(out, tuple) else out
                if patch is not None:
                    patch(li, t)
                lens[li] = self.lens_L(t[:, -1, :]).float().cpu()
                if li in keep:
                    for g in groups:
                        vs = []
                        for b, row in enumerate(pos):
                            ix = row.get(g) if g != "last" else [row["last"]]
                            if ix:
                                vs.append(t[b, ix, :].float().mean(0))
                            else:
                                vs.append(torch.full((t.shape[-1],), float("nan"), device=t.device))
                        caps[g][li] = torch.stack(vs).to(torch.bfloat16).cpu()
            return hook

        for li, layer in enumerate(self.layers):
            hooks.append(layer.register_forward_hook(mk(li)))
        try:
            out = self.model.model(**inputs)
        finally:
            for h in hooks:
                h.remove()
        hfin = out.last_hidden_state[:, -1, :].float()
        z = hfin @ self.Wyn.T.to(hfin.device)
        ny = len(self.yi)
        L = (torch.logsumexp(z[:, :ny], -1) - torch.logsumexp(z[:, ny:], -1)).cpu()
        res = {g: torch.stack([caps[g][li] for li in layer_ids], 1) for g in groups}
        res["lensL"] = torch.stack(lens, 1)
        res["L"] = L
        return res

    @torch.inference_mode()
    def capture_suffix_all_layers(self, inputs, pos):
        """Per-layer residual outputs at the suffix positions (aligned from the end), for patching.
        Returns list over rows of tensors (n_layers, n_suffix, hidden) bf16 on GPU."""
        n = len(pos[0]["suffix"])
        assert all(len(r["suffix"]) == n for r in pos)
        store = [None] * self.n_layers

        def mk(li):
            def hook(mod, args, out):
                t = out[0] if isinstance(out, tuple) else out
                store[li] = t[:, -n:, :].detach().clone()
            return hook

        hooks = [l.register_forward_hook(mk(i)) for i, l in enumerate(self.layers)]
        try:
            out = self.model.model(**inputs)
        finally:
            for h in hooks:
                h.remove()
        hfin = out.last_hidden_state[:, -1, :].float()
        z = hfin @ self.Wyn.T.to(hfin.device)
        ny = len(self.yi)
        L = (torch.logsumexp(z[:, :ny], -1) - torch.logsumexp(z[:, ny:], -1)).cpu()
        return torch.stack(store, 1), L  # (B, n_layers, n_suffix, hidden)
