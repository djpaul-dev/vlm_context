"""Internals harness: DJ's scorer plus attention edits and activation patches (brief 8.1 to 8.6).

One prompt per call (batch size 1), DJ's prompt, items and score formula. The language model runs
with eager attention so that a hook can edit its float mask. The vision tower keeps its default
kernel (sdpa), so the image features are the ones DJ's scorer computes for a single prompt.

Nothing here writes to disk. Activation caches are returned as GPU tensors and belong to the caller,
who drops them after each item.

    h = load()                                   # YesNoScorer + eager attention in the language model
    inputs, pos = h.prepare(item, cond, img)     # DJ's inputs, and the position groups of 8.3
    sets = control_sets(item, pos["rows"], pos["cols"])
    tg = h.targets(pos, sets)                    # evidence, ctrl1..3, all, allbut
    h.run(inputs)                                # clean
    h.run(inputs, edits=[k_full(pos, tg["evidence"])])
"""
import math
import re

import torch

from base import (  # noqa: F401  (paths, disk guard, items, DJ's files, boxes to tokens: no torch needed)
    FIGS, MIN_FREE_GB, MMLSQUOTA, REPO, REPORT, RESULTS, RESULTS_ROOT, box_tokens, cell_shares, config,
    control_sets, data, dj_rows, extra, free_gb, grow, item_question, load_items, matched_items, open_image,
    partner_id, perturb, quota, require_free_space, ring_sets, union_area, verdicts)
from vlm_context.model import YesNoScorer  # noqa: E402

NEG_INF = float("-inf")
ATTN_MODES = {  # name -> (argument of set_attn_implementation, (language model, vision tower) afterwards)
    "text-eager": ({"text_config": "eager", "vision_config": "sdpa"}, ("eager", "sdpa")),
    "eager": ("eager", ("eager", "eager")),
    "sdpa": ("sdpa", ("sdpa", "sdpa")),
}


# ---------------------------------------------------------------- edits (8.5) and named interventions (8.6)

def block(sources, targets, layers=None, heads=None):
    """Edit that blocks attention from `sources` to `targets` (value = -inf)."""
    return dict(layers=layers, heads=heads, sources=sources, targets=targets, value=NEG_INF)


def scale(sources, targets, alpha, layers=None, heads=None):
    """Edit that multiplies the post-softmax weight of the edges by alpha before the row is renormalized."""
    return dict(layers=layers, heads=heads, sources=sources, targets=targets,
                value=math.log(alpha) if alpha > 0 else NEG_INF)


def k_full(pos, targets):
    """Nothing after the image can read `targets` (a set of image tokens)."""
    return block(pos["post_image_pos"], targets)


def k_direct(pos, targets):
    """The question and the template tail cannot read `targets`; the caption and vision-end tokens still can."""
    return block(pos["post_caption_pos"], targets)


def k_relay(pos, targets):
    """The vision-end token and the caption cannot read `targets`; the question and the template tail still
    can. Sources = post_image_pos without post_caption_pos, so k_relay and k_direct together are k_full (V1)."""
    late = set(pos["post_caption_pos"].tolist())
    src = [p for p in pos["post_image_pos"].tolist() if p not in late]
    return block(torch.tensor(src, dtype=torch.long, device=pos["post_image_pos"].device), targets)


def k_cap(pos):
    """Nothing after the caption can read the caption."""
    return block(pos["post_caption_pos"], pos["caption_pos"])


# ---------------------------------------------------------------- the harness

class Harness:
    def __init__(self, scorer, attn="text-eager"):
        self.scorer = scorer
        self.processor = scorer.processor
        self.tok = scorer.processor.tokenizer
        ip = scorer.processor.image_processor
        self.merge, self.patch = ip.merge_size, ip.patch_size
        self.image_token_id = scorer.processor.image_token_id
        self.vision_end_token = scorer.processor.vision_end_token
        self.vision_end_id = scorer.processor.vision_end_token_id
        self.model = getattr(scorer, "model", None)
        self.mask_seen = None  # the mask the last edit hook received (unit test 1)
        if self.model is None:  # processor only: positions and boxes, no forward pass
            return
        self.core = scorer.model.model           # Qwen3VLModel
        self.lm = self.core.language_model       # Qwen3VLTextModel
        self.layers = self.lm.layers             # each decoder layer has .self_attn
        self.n_layers = self.lm.config.num_hidden_layers
        self.n_heads = self.lm.config.num_attention_heads
        assert len(self.layers) == self.n_layers
        assert self.core.config.image_token_id == self.image_token_id
        assert self.core.config.vision_config.spatial_merge_size == self.merge
        assert scorer.softcap is None, "DJ's formula has a soft cap for this model; the harness does not apply one"
        self.W = scorer.W
        self.yi, self.ni = list(scorer.yes_ids.values()), list(scorer.no_ids.values())
        self.yes_id, self.no_id = scorer.yes_ids["Yes"], scorer.no_ids["No"]
        self.yesno = set(self.yi) | set(self.ni)
        self.set_attn(attn)

    def set_attn(self, mode):
        spec, want = ATTN_MODES[mode]
        self.model.set_attn_implementation(spec)
        got = (self.lm.config._attn_implementation, self.core.visual.config._attn_implementation)
        assert got == want, f"attention implementation is {got} after asking for {mode}"
        self.attn = mode

    # ---- inputs, exactly as YesNoScorer.final_hidden builds them, for one prompt

    def make_inputs(self, prompt, img):
        text = self.scorer.render(prompt, True)
        return self.processor(text=[text], images=[[img]], padding=True, return_tensors="pt").to(self.scorer.device)

    def prepare(self, item, cond, img):
        prompt = data.prompt_text(item["captions"][cond], item_question(item))
        inputs = self.make_inputs(prompt, img)
        return inputs, self.positions(inputs, item, cond)

    def grid(self, inputs):
        t, gh, gw = (int(v) for v in inputs["image_grid_thw"][0].tolist())
        assert t == 1 and gh % self.merge == 0 and gw % self.merge == 0, (t, gh, gw)
        return gh // self.merge, gw // self.merge

    # ---- positions (8.3)

    def positions(self, inputs, item, cond):
        """Index tensors into the sequence for each group of 8.3, plus S, rows, cols and vision_end.

        The text groups come from tokenizing the rendered text after <|vision_end|> with offsets;
        each token goes to the group in which its first character lies. A token that starts in the
        caption and also holds the newline before 'Question' (such as '.\\n') is a caption token."""
        ids = inputs["input_ids"][0].tolist()
        S = len(ids)
        img = [i for i, t in enumerate(ids) if t == self.image_token_id]
        assert img and img == list(range(img[0], img[-1] + 1)), "image tokens are not one contiguous run"
        rows, cols = self.grid(inputs)
        assert len(img) == rows * cols, (len(img), rows, cols)
        ve = img[-1] + 1
        assert ids[ve] == self.vision_end_id, "no <|vision_end|> right after the image"

        caption = item["captions"][cond]
        assert caption is not None, f"{item['id']} has no {cond} caption"
        q = item_question(item)
        prompt = data.prompt_text(caption, q)
        tail_text = self.scorer.render(prompt, True).split(self.vision_end_token, 1)[1]
        assert tail_text.startswith(prompt), "the chat template changed the prompt text"
        enc = self.tok(tail_text, add_special_tokens=False, return_offsets_mapping=True)
        assert list(enc["input_ids"]) == ids[ve + 1:], "tokens after <|vision_end|> differ from input_ids"
        off = [tuple(o) for o in enc["offset_mapping"]]
        base = ve + 1
        n_cap = len(f"Caption: {caption}") if caption else 0
        n_prompt = len(prompt)
        cap = [base + j for j, (s, e) in enumerate(off) if s < n_cap]
        que = [base + j for j, (s, e) in enumerate(off) if n_cap <= s < n_prompt]
        tail = [base + j for j, (s, e) in enumerate(off) if s >= n_prompt]
        assert que and tail and tail[-1] == S - 1, (item["id"], cond)
        assert cap + que + tail == list(range(base, S)), (item["id"], cond)
        assert bool(cap) == bool(caption), (item["id"], cond)

        # X's phrase inside the question: 'Is there {indef} in this image?'
        _, plural, indef, _ = data._np(item["x"])
        q0 = n_prompt - len(q)
        assert tail_text[q0:n_prompt] == q
        p0 = q0 + len("Are there " if plural else "Is there ")
        p1 = p0 + len(indef)
        assert tail_text[p0:p1] == indef, (q, indef)
        xq = [base + j for j, (s, e) in enumerate(off) if n_cap <= s < n_prompt and s < p1 and e > p0]
        assert xq, (item["id"], q)

        # mentions of X's head noun inside the caption, found as data.mentions finds them
        xc = []
        if caption:
            low = caption.lower()
            assert len(low) == len(caption), "lower-casing changed the caption's length"
            forms = data.noun_forms(item["head"])
            c0 = len("Caption: ")
            spans = [(c0 + m.start(), c0 + m.end()) for f in forms for m in re.finditer(rf"\b{re.escape(f)}\b", low)]
            assert bool(spans) == data.mentions(caption, forms)
            xc = sorted({base + j for j, (s, e) in enumerate(off) if s < n_cap for a, b in spans if s < b and e > a})

        dev = inputs["input_ids"].device
        T = lambda v: torch.tensor(v, dtype=torch.long, device=dev)  # noqa: E731
        return dict(image_pos=T(img), post_image_pos=T(list(range(ve, S))), caption_pos=T(cap),
                    question_pos=T(que), xq_pos=T(xq), xc_pos=T(xc), tail_pos=T(tail), last_pos=T([S - 1]),
                    post_caption_pos=T(que + tail), S=S, rows=rows, cols=cols, vision_end=ve,
                    n_image_tokens=len(img))

    def targets(self, pos, sets):
        """Sequence positions of each target set of 8.6. `sets` comes from control_sets(), with
        ring_sets() merged in when the grown sets are wanted. A control set that is not valid is None."""
        img = pos["image_pos"]
        take = lambda toks: img[torch.tensor(toks, dtype=torch.long, device=img.device)]  # noqa: E731
        keep = torch.ones(len(img), dtype=torch.bool, device=img.device)
        keep[torch.tensor(sets["evidence"], dtype=torch.long, device=img.device)] = False
        out = {"evidence": take(sets["evidence"]), "all": img, "allbut": img[keep]}
        for c in ("ctrl1", "ctrl2", "ctrl3"):
            out[c] = take(sets[c]["tokens"]) if sets[c]["valid"] else None
        for c in ("evidence_b1", "ctrl1_b1"):    # only when ring_sets() was merged into sets
            if c in sets:
                out[c] = take(sets[c]) if sets[c] is not None else None
        return out

    # ---- the primitive (8.5)

    @torch.inference_mode()
    def encode(self, inputs):
        """The vision tower's output for these inputs. Passing it back as run(..., vision=...) skips the
        vision tower; the language model receives the same tensors either way."""
        return self.core.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)

    def _forward(self, inputs, vision):
        if vision is None:
            return self.core(**inputs)
        kw = {k: v for k, v in inputs.items() if k != "pixel_values"}
        return self.core(**kw, mm_encoder_outputs={"image": vision})

    def _score(self, out):
        h = out.last_hidden_state[:, -1, :].float()
        z = h.to(self.W.device) @ self.W.T
        lo = torch.logsumexp(z[:, self.yi], -1) - torch.logsumexp(z[:, self.ni], -1)
        top = int(z.argmax(-1)[0])
        return dict(ld=lo[0].item(), raw=(z[0, self.yes_id] - z[0, self.no_id]).item(),
                    top_token=self.tok.decode([top]), top_is_yesno=top in self.yesno)

    def _edit(self, e, dev):
        T = lambda v: None if v is None else torch.as_tensor(v, dtype=torch.long, device=dev).reshape(-1)  # noqa: E731
        layers = None if e.get("layers") is None else [int(i) for i in e["layers"]]
        return dict(layers=layers, heads=T(e.get("heads")), sources=T(e["sources"]), targets=T(e["targets"]),
                    value=float(e["value"]))

    def _mask_hook(self, edits):
        def hook(module, args, kwargs):
            m = kwargs.get("attention_mask")
            self.mask_seen = m
            if not (torch.is_tensor(m) and m.is_floating_point() and m.dim() == 4
                    and m.shape[0] == 1 and m.shape[1] == 1 and m.shape[2] == m.shape[3]):
                raise RuntimeError("expected a float (1, 1, S, S) attention mask in the hook, got "
                                   f"{type(m).__name__} {getattr(m, 'dtype', None)} {tuple(getattr(m, 'shape', ()))}")
            blocked = torch.finfo(m.dtype).min
            new = m.expand(-1, self.n_heads, -1, -1).clone() if any(e["heads"] is not None for e in edits) else m.clone()
            if any(e["value"] != NEG_INF for e in edits):
                new = new.float()  # so that log(alpha) is added exactly; the scores are bf16 and convert without loss
            v = new[0]
            for e in edits:
                src, tgt = e["sources"], e["targets"]
                if src.numel() == 0 or tgt.numel() == 0:
                    continue
                if e["heads"] is None:
                    idx = (slice(None), src[:, None], tgt[None, :])
                else:
                    idx = (e["heads"][:, None, None], src[None, :, None], tgt[None, None, :])
                if e["value"] == NEG_INF:
                    v[idx] = blocked
                else:
                    v[idx] = v[idx] + e["value"]
            kwargs["attention_mask"] = new
            return args, kwargs
        return hook

    @staticmethod
    def _layer_hook(i, patches, cap_pos, store):
        def hook(module, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            if patches:
                hs = hs.clone()
                for pos, acts in patches:
                    hs[0, pos, :] = acts[i].to(hs.dtype)
            if store is not None:
                store[i] = hs[0, cap_pos, :].clone()
            if args:
                return (hs,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = hs
            return args, kwargs
        return hook

    @torch.inference_mode()
    def run(self, inputs, edits=(), patches=None, vision=None, capture=None, on_weights=None):
        """One forward pass of the backbone. Returns ld, raw, top_token and top_is_yesno.

        edits       dicts {layers, heads, sources, targets, value}; layers and heads are lists or None
                    for all. value = -inf blocks the edges; value = log(alpha) scales their weight.
        patches     a dict or list of dicts {positions, cache}: the input of every decoder layer at
                    `positions` is overwritten with the donor's cached input for that layer.
        capture     positions whose layer inputs to cache; the result then has 'cache', a dict with
                    'positions' and 'acts' (one (n_positions, hidden) tensor per layer, on the GPU).
        vision      output of encode() for the same image, to skip the vision tower.
        on_weights  called as on_weights(layer, weights) with each layer's returned attention weights.
        """
        L = self.n_layers
        dev = inputs["input_ids"].device
        per_layer = [[] for _ in range(L)]
        for e in edits:
            e = self._edit(e, dev)
            for i in (range(L) if e["layers"] is None else e["layers"]):
                per_layer[i].append(e)
        plist = [patches] if isinstance(patches, dict) else list(patches or [])
        prows = []
        for p in plist:
            pos = torch.as_tensor(p["positions"], dtype=torch.long, device=dev).reshape(-1)
            where = {int(v): r for r, v in enumerate(p["cache"]["positions"].tolist())}
            rows = torch.tensor([where[int(v)] for v in pos.tolist()], dtype=torch.long, device=dev)
            prows.append((pos, [a.index_select(0, rows) for a in p["cache"]["acts"]]))
        cap_pos = None if capture is None else torch.as_tensor(capture, dtype=torch.long, device=dev).reshape(-1)
        store = None if capture is None else [None] * L
        handles = []
        try:
            for i, layer in enumerate(self.layers):
                if per_layer[i]:
                    handles.append(layer.self_attn.register_forward_pre_hook(self._mask_hook(per_layer[i]), with_kwargs=True))
                if prows or store is not None:
                    handles.append(layer.register_forward_pre_hook(self._layer_hook(i, prows, cap_pos, store), with_kwargs=True))
                if on_weights is not None:
                    handles.append(layer.self_attn.register_forward_hook(lambda mod, a, out, i=i: on_weights(i, out[1])))
            res = self._score(self._forward(inputs, vision))
        finally:
            for hd in handles:
                hd.remove()
        if store is not None:
            assert all(s is not None for s in store)
            res["cache"] = dict(positions=cap_pos, acts=store)
        return res


def load(attn="text-eager"):
    """DJ's loader (bf16, processor defaults), then eager attention in the language model."""
    return Harness(YesNoScorer(), attn=attn)


def load_processor_only():
    """Processor and tokenizer without the model, loaded as YesNoScorer.__init__ loads them.
    Enough for positions(), grid() and the box-to-token maps; run() is not available."""
    from transformers import AutoProcessor
    s = YesNoScorer.__new__(YesNoScorer)
    s.processor = AutoProcessor.from_pretrained(config.MODEL_ID)
    s.processor.tokenizer.padding_side = "left"
    s.device = "cpu"
    return Harness(s)
