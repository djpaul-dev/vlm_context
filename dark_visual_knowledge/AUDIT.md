# AUDIT: what the follow-up reuses, and the Phase-0 decisions

Written 2026-12-13 after reading the brief and `~/vlm_context/RESULTS.md` (rounds 1–3) in full.
Nothing in `~/vlm_context` outside this directory was changed.

## 1. What is reused

| what | where | how it is used here |
|---|---|---|
| Scorer and **L** | `src/vlm_context/model.py` (`YesNoScorer`) | Imported unchanged. L = logsumexp(z over "Yes","yes","YES") − logsumexp(z over "No","no","NO") at the answer slot, fp32, Gemma pre-softcap. (RESULTS.md calls it "z_yes − z_no"; the code's log-sum-exp form is the definition used.) |
| Prompt, system prompt, question wording | `data.prompt_text`, `data.question` ("exist"), `config.SYSTEM_PROMPT` | Unchanged: `[system "Answer with yes or no."] [user: <image> "Caption: …\nQuestion: Is there X in this image?"]`. |
| Items, captions | `data/items.jsonl` (666 present + 666 borrowed absent, 350 photos) | Present items → erased units; absent items → constructed units. |
| Hard absent X | `data/hard_absent.jsonl` (148 named + 19 pushed, eye-confirmed absent) | Natural units, with none / full / naming captions; nonvisual (Tier C sentences without X) and length-matched filler added here. |
| Asserted caption | `data.assertion` ("There is a X.") | Constructed units and erased units. |
| Filler | `extra.filler` | `fillerfull` = filler cut to each photo's full-caption length (model's own tokenizer). |
| Edits | `perturb.blur_boxes`, `perturb.grey_boxes`, `inpaint/*.png` | Erased variants: blur (all 666), grey and inpaint (the 208 matched). |
| Eye-check verdicts | `eyecheck/*.tsv` | d1 (another X outside the boxes) → excluded from probe training; inpaint failures → probe validation (ii); c1 → flags on constructed units; "clean" = matched ∧ d1≠yes ∧ no inpaint failure (131 items, as in RESULTS.md D). |
| Cached L | `outputs/<model>/*.jsonl` | Used to check the new runs (`scripts/sanity.py`: r = 0.9999, median abs diff 0.13 from batch composition, sign agreement 100% on the smoke set). New runs are needed anyway because activations were never saved. |
| Slurm conventions | `slurm/env.sh`, `gpu_py.sh` pattern | `dark_visual_knowledge/slurm/gpu_py.sh` sources `../slurm/env.sh`. |
| Throughput | RESULTS.md compute tables | Qwen-4B ~5.5 passes/s, Qwen-8B ~3.7, Gemma-12B ~7–8 (scoring only). |

Not reused: the occlusion/AnswerMap maps (different question), the wording runs (only as a text-rescue idea, §3.4).

## 2. A structural fact that changes the question

**In this prompt the image comes before the caption, and both model families attend causally over
the text. So the hidden states at image positions cannot depend on the caption at all.** The
visual evidence is never "lost" at the image positions. Whatever the caption does, it does
downstream, in the positions that read the image: the question tokens (especially the X tokens)
and the answer slot.

Consequences:
- The **dark/lost readout is defined at the read-out positions** (X tokens, answer slot, question
  mean), per layer. The image-position probe is still trained and validated. It answers "does the
  model's visual encoding separate original from erased?", and that answer holds unchanged in the
  captioned run.
- **Patching image positions is a no-op** and is not swept. Patching sweeps the question/answer
  positions (`last`, `x`, the whole `suffix`). These tokens are identical in both prompts, so they
  align exactly between the caption-free and captioned runs.
- The brief's check ("probe image positions before the caption, which the caption cannot attend
  to") is therefore true of *all* image positions. `scripts/invariance.py` verifies it numerically
  (batch size 1 vs a padded-batch noise reference); see the pilot section.

So the reframed question becomes: **when the caption pushes L toward yes, is "X absent" still
decodable at the positions that read the image (dark), or has the caption overwritten it there too
(lost)?** And in which layers does the caption's influence enter those positions?

## 3. Decisions

### 3.1 Sample size → (a) + (b, constructed) + (c), continuous outcome first

- **(a) Continuous L shift is the primary outcome.** Every pair contributes its shift
  L(caption) − L(none) and a probe score. Binary flips are reported as a secondary view.
- **(b) Constructed absent: borrowed absent X + the false caption "There is a X."** (666 items,
  the round-2 PIH set; c1 verdicts kept as flags, so a cleaned subset excluding eye-checked
  present/ambiguous can be reported). This is plentiful: Qwen-4B flips 67/666 no→yes (cached). It is
  labelled **constructed** and never pooled with natural captions. Mismatched natural captions
  from other photos were not added in Phase 0. They are a cheap later addition if the natural set
  stays too thin.
- **(c) Erased items carry the most weight:** 666 present items, original vs blurred, under
  "There is a X." and under the Seen sentence that names X ("answer"). Cached Qwen-4B flips:
  142/666 no→yes for erased+asserted, 164/666 for erased+answer. For grey/inpaint, the 208 matched
  items. The evidence is removed by construction, so erased items are also the probe's
  training contrast (caption-free only) and the "lost-by-construction" control (see §3.2).
- The natural named set stays the headline *natural* case, but at n = 148 (30 test photos' worth)
  it is reported on all 148 with the probe and threshold fixed beforehand on erased train/val
  data: no natural item is used for tuning. A test-only line is reported too.

### 3.2 Boundary confound → stratify every dark/lost number by the caption-free L

All dark/lost shares and rescue fractions are reported in bins of L₀ = L(no caption):
`< −10`, `−10…−5`, `−5…0`, `> 0`. A logistic model, dark ~ source + L₀, is fitted as a check. Two
additional guards:
- **Erased items are, by construction, cases where the evidence is gone from the image.** If the
  probe calls an erased-item captioned run "absent", that means the *read-out positions* still
  carry the absence. It does not mean the image retained X.
- The probe's score in the **caption-free** run (s₀) is kept next to its captioned score (s₁), so
  "dark" can be separated from "was never decodable" (s₀ already says present → not counted as a
  caption-induced loss).

### 3.3 Model roles and readout

- Roles as proposed: **Qwen3-VL-4B main**, **Qwen3-VL-8B scale check**, **Gemma-4-12B resistant contrast**.
- **LatentLens** (arXiv 2602.00462; github.com/McGill-NLP/latentlens) is a training-free
  nearest-neighbour lens: it maps a hidden state to phrases from a precomputed index of contextual
  text-token embeddings. Pre-built indices exist for Qwen3-VL-8B (32 GB) but **not for
  Qwen3-VL-4B or Gemma-4**. Building one takes about 13 h per model for the paper's corpus. It
  returns descriptions, not a presence decision, so it would need a further rule to yield
  "absent". **Decision: linear probes (main) + logit-lens L per layer (secondary), stated as such.**
  LatentLens is noted as an optional qualitative check on Qwen-8B only, and only if disk allows
  (149 GB free on the shared file system at the start).
- Gemma question ("pushed in the middle then suppressed, or never pushed?") is answered with the
  logit-lens L shift per layer at the answer slot, plus patching rescue per layer.

### 3.4 Rescue arms

Cached scores (`scripts/dev/false_no.py`) show caption-induced errors in **both** directions:
- false **yes** on absent/erased X under captions that name X (Qwen-4B: constructed 67, erased
  142–164, natural 13.5% of 148);
- false **no** on *present* X under captions that do not name X (Qwen-4B, original image:
  unrelated caption 105/666 yes→no, visual 37/474, nonvisual 38/658, filler 40–61; Gemma-12B:
  unrelated 154/666).

So visual emphasis (B2) has a real target: present objects that the caption makes the model miss.
It is **kept, but reduced to L1** (highlight with the existing SAM3 masks / boxes, the mirror of
erasure) on present items under unrelated/visual/nonvisual captions. L2/L3 (GEPA-selected tools,
generative editing) are deferred. Stage B also needs a reflection LM for GEPA. No API key is set
up on the cluster, so GEPA would have to run a local model as the reflector; this is flagged in
PLAN.md.

A cheap text arm that RESULTS.md already supports: the round-2 wording "Is the X **visible**?"
weakened the asserted caption's pull by 2–3 L on blurred X. It is added to B1 as a third text arm
next to the hand-written instruction.

### 3.5 Other things in RESULTS.md that matter

- **Gemma's opposite behaviour** (−1.0 L on natural named, −1.7 on constructed) means Gemma has
  few caption-induced false yeses to call dark or lost. For Gemma the question becomes *where*
  the push is blocked (layerwise), not the dark/lost share.
- **Qwen's push is additive in L and interacts with blur** (round 3 B): the push grows as the
  object fades. This predicts that erased items, whose evidence is weaker, get a bigger push than
  natural absent ones. The shift is stratified by source for this reason.
- **Most "still yes after erasing" is incomplete boxes** (d1): d1 = yes items are excluded from
  probe training and from "erased" dark/lost tables (reported separately).
- **Label noise in borrowed absent X** (c1): constructed tables are given both with and without
  c1 present/ambiguous items.
- **The answer-stating caption shrinks the drop in small models and enlarges it in larger ones**
  (round 3 F), so Qwen-8B may behave more like Gemma than like Qwen-4B on erased items. That
  is the scale check.

## 4. Pilot (≤50 items per source per model)

Run 2026-12-13 (job 14392237, Qwen-4B, 5.6 min on one L40). Gemma/8B pilots crashed after their
invariance step because of a missing output folder; their extraction was folded into the main run.

**Invariance of image positions to the caption** (`scripts/invariance.py`, 6 natural items):
relative Frobenius difference of the image-token states, per layer, max over layers.

| model, precision | caption vs none | other question vs none | exact rerun | none, padded batch vs alone |
|---|---|---|---|---|
| Qwen-4B bf16 | 0.064–0.088 | 0 | 0 | 0.23–0.93 |
| Qwen-4B **fp32** | **0.4–1.8 × 10⁻⁵** | 0 | 0 | 0.8–1.9 × 10⁻⁴ |
| Qwen-8B bf16 | 0.078–0.11 | 0 | 0 | 0.31–1.8 |
| Gemma-12B bf16 | 0.16–0.21 (last layer 0.07–0.09) | 0 | 0 | 0.19–0.28 |

The caption leaves the image states unchanged up to floating-point precision: in fp32 the
difference falls by ~4 orders of magnitude. The bf16 differences come from sequence length and
padding, not from caption content. Gemma could not be run in fp32 on one 46 GB GPU; its bf16
pattern matches Qwen's.

**Logit lens at the answer slot** (Qwen-4B pilot, mean L(caption) − L(none) by layer):
the caption's push is ≈ 0 or slightly negative up to layer 15, appears at layer ~19 (+1.8 for
natural full/naming), and grows to the output (+5.9 to +7.0 at layer 35). Nonvisual captions and
length-matched filler stay within ±1.2 at every layer. These are the right controls.

**Patching** (Qwen-4B pilot, 36 pairs, ratio of summed L undone to summed shift):

| position set | layer 8 | 12 | 16 | 20 | 24 | 28+ |
|---|---|---|---|---|---|---|
| whole suffix | −0.14…0.28 | −0.18…0.61 | 0.66–0.88 | 0.81–0.96 | 0.96–1.00 | ≈1.0 |
| X tokens only | −0.20…0.25 | 0.0–0.44 | **0.15–0.57** (peak) | 0.08–0.28 | ≈0 | ≈0 |
| answer slot only | ≈0 | ≈0 | 0.0–0.10 | 0.17–0.32 | 0.81–0.90 | 0.88–1.0 |

So the caption's effect moves into the question tokens between layers ~12 and ~20, peaking at
the X tokens around layer 16. The answer slot takes it over between layers 20 and 24. Patching
the X tokens alone at layer 16 undoes 45–57% of the shift for natural items but only 15–18% for
erased items. Erased items get more of their push elsewhere in the suffix.

**Probe pilot** (Qwen-4B, 32/11/6 train/val/test pairs, blur-only contrast): val AUC ≥ 0.82 at
every layer for every group, but **the contrast is confounded**. The image-mean probe calls
50–76% of *unedited* natural-absent photos "present" (it detects blur, not X). The X-token probe
at mid layers transfers better (layer 16: present originals 90% present, natural absent 4%,
constructed absent 9%, clean-blurred 0%, clean inpainted 10%). **Decision:** add
random-region-blur controls and train on {orig, control-blur} vs {object-blur, borrowed absent
orig/control-blur}. The blur-only probe is kept as a reported contrast. Shuffled-label val AUC
was 0.31–0.66 on this tiny val set; it is reported at full scale.

**Decision at the gate.** The design held up, and the confound has a fix. Because the brief said
to run overnight without supervision, I went ahead with Stage A at full scale (logged in
LOG.md) rather than stopping for review.
