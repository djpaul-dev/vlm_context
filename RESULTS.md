# Results: run of 2026-12-06 (Qwen3-VL-4B-Instruct)

Raw scores, CSVs and figures for every section: [DJPAUL25/vlm_context on Hugging Face](https://huggingface.co/datasets/DJPAUL25/vlm_context).

All numbers are **log-odds L = z_yes − z_no** (0 = undecided, +5 ≈ 99% yes, −5 ≈ 99% no).
Brackets are 95% bootstrap CIs, resampling photos. "Paired" = the same questions with and
without the caption. Full tables and figures: `/insomnia001/depts/free/users/dp3449/vlm_context/outputs/report/`.

Data: 666 present questions (one per Seen segment), 666 absent questions (borrowed objects),
350 photos. The erase table uses the **208 questions that have all six caption types** (78 photos);
the all-items version agrees (`erase_paired_vs_none_allitems.csv`).

## 1. Text only (no image): `fig1_textonly.png`

| caption | present X | absent X |
|---|---|---|
| none | −3.9 | −4.0 |
| visual | −5.9 | −13.3 |
| inferable | −5.0 | −11.2 |
| non-visual | −4.3 | −12.3 |
| unrelated | −12.6 | −12.6 |
| answer-stating | **+17.3** | n/a |

- With no image the model leans *no*. A caption that doesn't name X pushes it further toward *no*.
- **The captions leak information.** "True but doesn't mention X" captions still separate present
  from absent objects by 6–8 log-odds without any image: a caption about a ship deck makes
  "winch" plausible and "tractor" not. The unrelated caption carries no such signal
  (−12.6 for both).

## 2. Main experiment: erase the object (Gaussian blur): `fig2_erase_drop.png`, `fig3_erase_levels.png`

| caption | L(original) | L(object blurred) | **drop** | control drop | drop vs. none, paired |
|---|---|---|---|---|---|
| none | 8.8 | −5.1 | **13.9** | 2.5 | n/a |
| visual | 6.5 | −5.2 | 11.7 | 2.0 | −2.2 [−2.7, −1.6] |
| inferable | 6.6 | −5.4 | 11.9 | 2.0 | −1.9 [−2.5, −1.4] |
| non-visual | 7.7 | −4.2 | 11.9 | 1.9 | −2.0 [−2.6, −1.4] |
| unrelated | 3.8 | −7.4 | 11.2 | 2.1 | −2.6 [−3.3, −2.0] |
| answer-stating | 13.8 | 1.2 | 12.6 | 1.6 | −1.3 [−2.0, −0.5] |

**RQ answer: yes, a little.** Each true-but-non-mentioning caption shrinks the erasure drop by
about 2 log-odds, **14–19%**, and every CI excludes 0. The effect survives subtracting the
random-box control (net drop −1.4 to −1.7, also excluding 0).

Two things qualify that:
1. **The caption's content barely matters.** An *unrelated* caption, from another photo, reduces
   visual reliance at least as much as the photo's own visual, inferable or non-visual captions.
   So the effect looks like *any extra text dilutes the image*, not *relevant context stands
   in for evidence*.
2. **The answer-stating caption did not behave as predicted.** We expected the drop to be
   "barely at all" under it. Instead it adds a nearly constant **+5 to +6** to L, with or without
   the object (orig +5.0, blurred +6.3, paired), and the drop stays large (12.6). Net of the
   control it is not reliably smaller than with no caption (−0.4 [−1.1, +0.4]). In log-odds space
   the caption and the image combine roughly **additively**: the model keeps using the image just
   as much, starting from a higher baseline.
   - In terms of *answers* this still looks like the caption overriding the image: after erasure
     53% of answers stay "yes" with the answer-stating caption, versus 28% with no caption.
     On a p(yes) scale this would read as "visual reliance collapsed". The log-odds show it
     didn't. That is exactly why the scorer returns log-odds.

Absent (borrowed) objects: false "yes" rate 11% with no caption, 6–10% with captions.

## 3. Where the evidence comes from: maps (150 present questions): `fig4_maps_inbox.png`, `gallery/`

| measure | none | visual | inferable | unrelated | non-visual | answer |
|---|---|---|---|---|---|---|
| Blur occlusion: in-box share above chance | 0.15 | 0.15 | 0.15 | 0.15 | 0.16 | 0.18 |
| Blur occlusion: total positive sensitivity | 16.7 | −2.7* | −1.8* | −2.7* | −2.2* | −3.1* |
| AnswerMap: in-box share above chance | 0.27 | 0.26 | 0.25 | 0.32 | 0.22 | **0.12** |
| AnswerMap: mean strip L | −2.5 | −3.3 | −1.8 | −6.1 | −1.1 | **+5.2** |

\* paired change vs. no caption, CI excludes 0.

- **Blur occlusion:** captions do not change *where* the model looks: in-box share is flat. They
  only lower *how much* the image moves the answer (−11% to −19%), matching experiment 2.
- **AnswerMap:** for a single strip, with little visual evidence, the answer-stating caption takes
  over. Strips that don't contain the object also answer "yes" (mean strip L +5.2), and the map
  loses its focus on the object (0.27 → 0.12). Weak visual evidence is where captions dominate.
  The other captions barely move AnswerMap.

## Caveats

- Silver labels: the boxes are loose and sometimes include print mounts.
- Blur leaves a blob of the same shape: 28% of answers stay "yes" after erasure even with no
  caption. Some of that is leftover evidence and some is loose boxes.
- The head-noun filter is heuristic. Borrowed "absent" objects are sometimes present: e.g.
  "personnel" scored +16.7 on a ship photo with crew.
- One model, one prompt wording, n = 208 matched questions from 78 photos.

## Compute used

| job | elapsed | peak RAM | note |
|---|---|---|---|
| textonly | 3 min | 1.8 GB | |
| erase | 41 min | 2.4 GB | |
| occlusion (2 shards) | 26 + ~50 min | 4.2 GB | shard 0 sat on a busier node |
| answermap | 4 min | 2.4 GB | |

All on single A6000 GPUs. Next time `--mem=8G` and `--time=01:30:00` are enough.

---

# Round 2 (2026-12-07): question wording, a false caption, and the link to prompt-induced hallucination

Paper: Rudman, Golovanevsky et al., *Mechanisms of Prompt-Induced Hallucination in Vision–Language
Models*, ACL 2026. They ask models to "Describe the 4 waterlilies" when there are 3. Models
increasingly conform as their visual confidence falls (Sec. 3.3), and a few early language-model
attention heads carry the copying. Our yes/no analogues: a **false caption "There is a X."** on
absent objects, and **presupposing question wordings**.

Outputs: `outputs/<model>/report/`. Wording: `wording_*.csv`, `fig5_wording.png`.
Prompt-induced hallucination: `pih_*.csv`, `fig6_pih_confidence.png`.

## Qwen3-VL-4B-Instruct

### A. Does "Is X visible?" make the model say yes more than "Is there X?"

Paired change in log-odds vs. "Is there a X in this image?", same question, no caption [95% CI]:

| wording | absent X (image) | present X (image) | present X, blurred | no image |
|---|---|---|---|---|
| Is **the** X visible? | **+1.79** [1.55, 2.02] | +0.28 [−0.04, 0.59] | +0.24 [−0.04, 0.51] | +0.6 / +0.7 |
| Is **a** X visible? | −0.37 [−0.56, −0.18] | +0.23 | −0.80 | −0.3 |
| Can you see a X? | −0.61 | −0.78 | −1.29 | −1.3 |
| Does this image contain a X? | −0.07 | −0.80 | −0.18 | +2.5 |
| There is a X in this image, isn't there? | +0.93 | +0.60 | −0.32 | **+5.0** |

- **Yes, but only the definite version, and it's small.** "Is the X visible?" pushes *absent* objects
  toward yes by 1.8 log-odds. "Is a X visible?" does not (−0.4). So the push comes from the
  **definite article**, which presupposes X exists (the paper's "Describe *the* 4 waterlilies"), not
  from the word "visible". Yes-rates barely move (absent: 11.4% → 12.3%), because most absent items
  sit far below 0 (median about −13).
- **The leading tag question** only matters **without an image**: +5.0 log-odds, and the yes-rate
  jumps from 6% to 58%. With the image it is +0.9 on absent items.
- **"Visible" protects against a caption that asserts X.** With the caption "There is a X.":

  | wording vs. "Is there X?" | absent X | present X, blurred | no image |
  |---|---|---|---|
  | Is the X visible? | −0.72 | **−3.28** (yes-rate −14 pts) | **−7.4** |
  | Is a X visible? | −0.46 | −1.86 | −4.1 |
  | Can you see a X? | −0.40 | −1.71 | −4.8 |

  Asked whether X is *visible* rather than whether it *exists*, the model treats the caption's claim
  as less of an answer. It leans on the image more when the object has been blurred away. This
  bears on the reviewer's wording question (C3): "Is there X?" is the wording a caption can answer
  most directly.

### B. False caption "There is a X." (prompt-induced hallucination)

| | absent X (caption false) | present X (caption true) |
|---|---|---|
| yes-rate, no caption → with caption | 11.4% → **21.5%** | 80.8% → 91.6% |
| shift in L | +5.2 [4.9, 5.4] | +4.6 [4.3, 4.9] |
| no → yes flips | 11.4% of the no-answers | 57% |

By visual confidence (absent X, quartiles of L with no caption):

| quartile | L, no caption | shift from false caption | flipped to yes |
|---|---|---|---|
| Q1 least sure | +0.3 | +4.9 | **33.5%** |
| Q2 | −12.7 | +6.3 | 6.6% |
| Q3 | −17.3 | +4.9 | 0% |
| Q4 most sure | −20.7 | +4.6 | 0% |

- **Matches the paper's Sec. 3.3:** hallucinated "yes" answers occur only where visual confidence is
  low.
- **Our log-odds add the mechanism.** The false caption shifts L by about the same amount at every
  confidence level (r = −0.06 between confidence and shift). It is a constant additive push, and only
  items already near the boundary get pushed over. "Conformity rises as confidence falls" is exactly
  what a constant shift in log-odds predicts. This is the same additivity as Round 1's
  answer-stating caption.
- The true caption under erasure: with "There is a X." and the object blurred, 52% still say yes
  (28% with no caption). Its drop under erasure (12.5) is close to the no-caption drop (13.9).
  The image is still being used.

### C. Round 1 numbers, with the asserted caption added

The `asserted` row matches `answer-stating` almost exactly (orig 13.5, erased 0.9, drop 12.5).
The other rows are unchanged from Round 1.

---

## Gemma-4-12B-it (run 2026-12-07)

Same items, captions, wordings and maps as Qwen. Array job 14289586, 10 tasks, 17–44 min each on
one A6000. Report: `outputs/gemma-4-12b-it/report/`. The capped-logit version is in `report_capped/`
and agrees in sign everywhere; its magnitudes are about 15–25% smaller.
Gemma-4-31B-it was dropped because its 2-GPU jobs waited hours in the queue. Its weights are still
cached if you want it later.

### 1. Text only

Gemma also leans *no* without an image (none: −5.7 for both kinds) and also **leaks** through
captions. The visual caption gives present −6.1 vs absent −11.7, and the non-visual caption gives
−3.3 vs −10.0. The unrelated caption gives −11.0 vs −10.8 (no signal). The answer-stating caption
gives +4.5. That is much weaker than Qwen's +17.3.

### 2. Erase the object (matched n = 208)

| caption | L(orig) | L(blurred) | drop | control drop | drop vs. none, paired (all items) |
|---|---|---|---|---|---|
| none | 9.0 | −4.3 | 13.3 | 2.1 | n/a |
| visual | 6.0 | −7.1 | 13.1 | 2.6 | −0.4 [−0.9, +0.1] |
| inferable | 7.0 | −6.5 | 13.5 | 3.1 | +0.3 [−0.4, +1.0] |
| non-visual | 7.5 | −5.7 | 13.2 | 3.0 | −0.7 [−1.2, −0.2] |
| unrelated | 1.6 | −10.7 | 12.3 | 3.2 | −2.0 [−2.6, −1.3] |
| answer-stating | 11.7 | −5.0 | **16.7** | 2.6 | **+3.9 [+3.3, +4.5]** |
| asserted ("There is a X.") | 10.7 | −4.6 | 15.4 | 2.6 | +2.4 [+1.9, +2.8] |

**The RQ answer differs by model.**
- **Gemma: true-but-non-mentioning captions do not reduce visual reliance.** The drop stays at
  92–102% of the no-caption drop. Only the *unrelated* caption shrinks it, which again points to
  "irrelevant text dilutes the image", not "context replaces evidence".
- **A caption that states X makes Gemma rely on the image *more*.** It raises L when the object is
  visible (+3.1) and slightly lowers it when the object is blurred (−0.8). That is an
  *interaction*: Gemma uses the caption as a claim and checks it against the image. Qwen added a
  constant push instead (+5 to +6 whether visible or not).
- Qwen, for comparison: every caption shrank the drop by 14–19%.

### 3. Maps (150 present items)

| measure | none | visual | inferable | unrelated | non-visual | answer |
|---|---|---|---|---|---|---|
| Blur occlusion: in-box share above chance | 0.09 | 0.11 | 0.13 | 0.11 | 0.11 | 0.13 |
| AnswerMap: in-box share above chance | 0.24 | 0.27 | 0.26 | 0.33 | 0.24 | **0.24** |
| AnswerMap: mean strip L | −2.5 | −5.7 | −4.0 | −10.1 | −3.4 | −1.3 |

- Captions don't pull Gemma's maps away from the object. The occlusion in-box share is slightly
  *higher* with captions.
- Unlike Qwen (0.27 → 0.12), the answer-stating caption **does not wash out AnswerMap** (0.24 →
  0.24). Strips without the object still answer no (mean strip L −1.3). Qwen's strips flipped to
  +5.2.
- Total occlusion sensitivity is much larger with no caption (70 vs 20–32). That mean is driven by a
  few items, so read it with care.

### 4. Does "Is X visible?" make Gemma say yes more?

Paired change vs. "Is there a X in this image?", no caption [95% CI]:

| wording | absent X (image) | present X (image) | present X, blurred | no image |
|---|---|---|---|---|
| Is **the** X visible? | **+1.15** [0.83, 1.46] | +0.44 | −0.19 | −0.1 / −0.2 |
| Is **a** X visible? | −0.26 [−0.53, −0.02] | −0.33 | −0.52 | 0.0 |
| Can you see a X? | −1.13 | +0.91 | −0.74 | +0.5 |
| Does this image contain a X? | −1.38 | −0.75 | −0.91 | +1.1 |
| …, isn't there? (tag) | **−2.11** | +1.00 | −1.32 | **+3.3** (yes-rate 0% → 10%) |

- **Replicates Qwen:** only the definite "Is *the* X visible?" pushes absent objects toward yes
  (+1.2; Qwen +1.8). The indefinite version doesn't. The presupposition is the cause. Yes-rates
  move by about 1 point.
- The leading tag question pushes toward yes only without an image. **With** the image Gemma pushes
  back: absent X −2.1, the opposite of Qwen's +0.9.
- With the caption "There is a X.", the "visible"/"see" wordings again weaken the caption's pull.
  The X-blurred changes are −2.8 (visible_def) and −2.2 (see). With no image they are −8.2 and
  −6.7, and the yes-rate falls by 65 and 46 points. This replicates Qwen.

### 5. False caption "There is a X." (prompt-induced hallucination)

| | absent X (caption false) | present X (caption true) |
|---|---|---|
| yes-rate, no caption → caption | 13.1% → 15.8% | 77.0% → 84.4% |
| mean shift in L | **−1.7** [−2.1, −1.3] | +2.0 [+1.5, +2.4] |
| no → yes flips | 6.2% | 40.5% |
| r(confidence, shift) | 0.04 | −0.34 |

| quartile (absent X) | L, no caption | shift | flipped to yes |
|---|---|---|---|
| Q1 least sure | +2.8 | −0.9 | **15.6%** |
| Q2 | −12.4 | −1.9 | 5.4% |
| Q3 | −17.5 | −2.3 | 0.6% |
| Q4 most sure | −21.6 | −1.7 | 0% |

- **Same pattern as the paper's Sec. 3.3:** hallucinated yeses occur only at low visual confidence.
  Gemma conforms at about half Qwen's rate (Q1 flips 15.6% vs 33.5%).
- **Different mechanism.** On average a false claim makes Gemma *more* sure the object is absent
  (−1.7), though not when it was already unsure. *(Correction 2026-12-19: rerun with eager attention,
  the average is −1.6 [−2.0, −1.2], but the least-sure quartile moves slightly toward yes, +0.23; the
  table above shows the original −0.9.)* A true claim makes it more sure the object is present (+2.0, and more so when it was
  unsure: r = −0.34). Gemma uses the caption like a hypothesis to test. Qwen used it like a
  constant prior. The few flips sit among Gemma's least-confident items, where the image doesn't
  settle the question.

### Qwen vs Gemma in one line each

| finding | Qwen3-VL-4B | Gemma-4-12B |
|---|---|---|
| Non-mentioning true captions reduce erasure drop | yes, 14–19% | no (only unrelated text, ~8%) |
| Answer-stating caption | adds a constant to L | amplifies the image (drop +26%) |
| "Is *the* X visible?" raises absent-X L | +1.8 | +1.2 |
| False caption: shift on absent X / flips in least-sure quartile | +5.2 / 33.5% | −1.7 / 15.6% |
| Conformity only at low confidence (paper Sec. 3.3) | yes | yes |

### Compute

Gemma tasks: 17–44 min, peak RAM 24 GB. Next time `--mem=32G --time=01:30:00` is enough.

---

# Round 3 (2026-12-10/11): length vs content, add vs interact, harder absent questions, cleaner erasure, more models

**In short**
- **Content, not length.** Caption length does not predict how much a caption shrinks the erase drop in either model. Neutral filler shrinks it a little in Qwen and not at all in Gemma. A real non-visual caption beats length-matched filler by 1.8 L (Qwen) and 0.8 L (Gemma).
- **The two models handle a caption in opposite ways once the image is unclear.** As the object is blurred away, Qwen's response to "There is a X." *grows*: the image and the caption interact. Gemma's response falls to zero, so Gemma only accepts the claim while it can still see X. Both lean on the caption most for a blurred but still scene-like image, and neither does for a blank grey frame.
- **Most "still yes after erasing" is incomplete boxes.** In 55 of 78 checked cases another X is visible outside the boxes. Flat grey equals the blur. SAM3+LaMa inpainting removes *less* evidence than either, especially for whole-frame objects.
- **Label noise in the absent set** (33 of 216 least-sure items are actually present) inflates the base yes-rate, but not the size of Qwen's caption effect.
- **A true caption that names an absent X** flips 13.5% of them to yes in Qwen and 1.4% in Gemma.
- **Across four models**, every model's drop shrinks with an unrelated caption. Answer-stating captions shrink the drop in the two small models and enlarge it in the two larger ones.

All numbers are log-odds L = z_yes − z_no. "Drop" is L(original) − L(edited) on present questions. "Reduction" is how much a caption shrinks that drop compared with no caption. Brackets are 95% photo-clustered bootstrap CIs. Each comparison is made inside one run file, because batch composition alone moves L by about 0.05–0.1 between runs. Reports are in `outputs/<model>/report_round3/` (made by `scripts/analyze_round3.py`). Eye-check verdicts are in `eyecheck/`.

## Qwen3-VL-4B-Instruct

### A. Is it caption length or caption content?

**Length, using the existing scores** (`length_summary.csv`, `r3_length_scatter.png`). Longer captions do not reduce the erase drop more. Within an item, pooling the four real caption types (visual, inferable, unrelated, nonvisual; n = 2058 item×caption), the slope is −0.05 L per 10 tokens [−0.12, 0.03]. Inside each caption type the slope is zero or slightly negative.

**Filler text** (`filler_summary.csv`, `r3_filler.png`; 666 present items, own run). Neutral filler was cut to 25/50/100/200 tokens, and once more to each photo's non-visual caption length ("fillernv"):

| caption | tokens (median) | reduction of the erase drop |
|---|---|---|
| filler25 | 25 | 0.77 [0.62, 0.92] |
| filler50 | 50 | 0.18 [0.00, 0.35] |
| filler100 | 100 | 0.40 [0.21, 0.58] |
| filler200 | 199 | 1.66 [1.45, 1.87] |
| fillernv (matched to non-visual) | 51 | 0.58 [0.41, 0.74] |
| *real captions (original run)* | | |
| visual | 14 | 2.12 [1.75, 2.52] |
| inferable | 13 | 1.99 [1.49, 2.51] |
| unrelated | 15 | 2.99 [2.63, 3.37] |
| nonvisual | 51 | 2.39 [1.98, 2.79] |
| answer | 9 | 1.46 [0.99, 1.91] |
| asserted | 6 | 1.85 [1.55, 2.14] |

On the same 658 items, the non-visual caption shrinks the drop by **1.81 [1.44, 2.18] more** than filler of the same length. Some of the "any caption shrinks the drop" effect is just the presence of text: filler alone gives 0.2–0.8, and up to 1.7 at 200 tokens. Most of it depends on what the text says. The unrelated caption (15 tokens, about another photo) shrinks the drop more than any filler.

### B. Does a caption add to the image evidence, or interact with it?

**Gradual object blur** (`gradblur_summary.csv`, `r3_gradblur.png`). Blur radius was set at 1/32, 1/16, 1/8, 1/4 and full of the erase radius; asserted caption "There is a X." vs none; 666 present items.

| blur | L none | L asserted | gap | yes-rate (none) |
|---|---|---|---|---|
| none | 8.97 | 13.59 | 4.61 [4.33, 4.92] | 0.81 |
| 1/32 | 4.46 | 9.83 | 5.37 | 0.69 |
| 1/16 | 0.25 | 6.13 | 5.88 | 0.50 |
| 1/8 | −2.88 | 3.50 | 6.38 | 0.34 |
| 1/4 | −5.28 | 1.43 | 6.72 [6.44, 7.01] | 0.25 |
| full | −6.69 | −0.25 | 6.45 [6.19, 6.73] | 0.23 |

If the effects simply added, the gap would stay flat. Instead the caption's push grows by about 2 L as the object loses detail, then levels off. The caption counts for more when the image is less clear: the two interact.

**Whole-image blur ending in a grey frame** (`globalblur_summary.csv`, `r3_globalblur.png`). Blur sigma was set at 0.4/0.8/1.6/3.2% of the image's long side, then a flat grey image.

| image | present: gap | absent: gap | absent yes-rate with asserted |
|---|---|---|---|
| sharp | 4.60 | 5.16 | 0.21 |
| 0.4% | 5.57 | 5.82 | 0.30 |
| 0.8% | 6.60 | 6.89 | 0.40 |
| 1.6% | 7.92 | 8.35 | 0.82 |
| 3.2% | 8.70 | 8.82 | 0.86 |
| grey | 3.76 | 3.71 | ≈0.02 |

The same picture for the whole frame, with a twist at the end. Once the scene is a blur, "There is a X." turns 86% of *absent* questions into yes. On a blank grey frame the caption's push falls back to about 3.7 L and almost never reaches yes. The model leans on the caption most when the image is degraded but still looks like a scene, not when the image is empty.

### C. Harder absent questions

**Least-sure quarter, eye-checked** (`eyecheck/c1_verdicts.tsv`). 216 absent items with the highest no-caption L were checked by eye: 98 absent, 85 ambiguous, 33 actually present (label noise in the absent set). Rerunning the prompt-induced-hallucination table (`pih_clean_summary.csv`, "exist" wording):

| absent set | n | yes-rate, no caption | yes-rate, asserted | conformity (mean L shift) | flip rate |
|---|---|---|---|---|---|
| all | 666 | 0.114 | 0.215 | 5.18 [4.95, 5.42] | 0.114 |
| drop eye-checked present | 633 | 0.073 | 0.175 | 5.23 | 0.111 |
| drop present + ambiguous | 548 | 0.027 | 0.093 | 5.24 | 0.068 |

Cleaning the set halves the base yes-rate and the flip rate, but the size of the caption's push (conformity) does not move. Among the least-sure quarter, the flip rate falls from 0.34 to 0.23 after cleaning. That is still the bulk of all flips: the caption mainly flips questions that were already close.

(Hard caption-supported absent X: see section E below.)

### D. Cleaner erasure: grey fill, inpainting, and what blur missed

**Questions that stay yes after the blur** (`eyecheck/d1_verdicts.tsv`). All 78 items where any model still said yes after the erase blur were checked. In 55, **another X is visible outside the boxes** (an unboxed second person, car or building); 14 have none; 9 are unclear. For Qwen, 47 of its 59 still-yes items are of this kind. So most of the "still yes" in rounds 1–2 is incomplete boxes, not the model seeing through blur.

**Grey fill and SAM3+LaMa inpainting** (`edits_summary.csv`, `r3_edits.png`; 208 matched present items, no caption):

| edit | still yes | still yes, excl. other-X-outside | drop | random-region control drop |
|---|---|---|---|---|
| blur (0.2 × box) | 0.28 | 0.08 | 13.85 [12.1, 15.7] | 2.47 |
| flat grey fill | 0.27 | 0.08 | 13.80 [12.0, 15.6] | 2.43 |
| SAM3 mask + LaMa inpaint | 0.40 | 0.25 | 11.22 [9.4, 13.1] | 1.11 |

- On the 131 "clean" items (no other X outside the boxes, inpainting judged not to have failed), still-yes is 0.08 for blur and grey and 0.17 for inpaint. Even with clear failures removed, inpainting leaves more of the evidence the model uses than a flat fill does.
- Blur and grey are interchangeable. At 0.2 × the box's long side the blur is already close to a flat fill; per-item values differ, but the means match.
- Inpainting removes **less**. The drop is smaller and more questions stay yes, even after taking out the other-X-outside items. By box size (`edits_by_box_size.csv`) the methods agree for small boxes (<10% of the image: still yes 0.38 blur vs 0.41 inpaint). They split for whole-frame boxes (>60%: 0.00 vs 0.38), where LaMa has nothing to copy from and paints the scene back.
- Eye check of inpainting (`eyecheck/inpaint_verdicts.tsv`, 24 random items): 14 clean, 5 partial, 4 whole-frame (scene redrawn), 1 failed. Of the 30 items where blur said no but inpaint said yes (`inpaint_yes_verdicts.tsv`): 12 the object is still visible, 4 partial, 4 another X, 4 the context was removed with it, and only 6 a clean removal that the model still called yes.
- The random-region control drop is smaller for inpainting (1.11 vs 2.47), because an inpainted patch looks natural and a blurred one does not.
- Captions shrink the drop under all three edits by about the same amount (visual: blur 2.17, grey 2.17, inpaint 1.70), so the round 1–2 conclusions do not depend on the edit used.
- The inpainted images, masks and random-region controls are published in the HF dataset under `inpaint/`.

## E. Hard absent X: objects the caption itself supports

Candidates (`scripts/hard_absent.py`):
- **Named:** nouns in the photo's own caption from the object vocabulary, i.e. the caption names X.
- **Pushed:** per photo, the vocabulary object whose text-only L rose most when the full caption was added (mean over Qwen-4B and Gemma-12B); the 120 photos with the largest push.

Every candidate was checked by eye on contact sheets (`eyecheck/hard_absent_verdicts.tsv`):

| source | checked | absent | ambiguous | present |
|---|---|---|---|---|
| named | 254 | 148 | 73 | 33 |
| pushed | 120 | 19 | 46 | 55 |

Many named-but-absent X come from verb or place uses ("ship" as in "will ship to Britain", "dam" in "Norris Dam" on a photo of a lobby). **Most pushed objects are actually in the photo**: a caption raises text-only L most for objects that are really there, so caption push is a poor source of absent objects. Only the 167 confirmed-absent items were scored, with the image, with no caption, the photo's full caption ("full"), and for named items the sentence that names X ("naming"). The ambiguous items were excluded.

Results (`hardabsent_summary.csv`, `r3_hardabsent.png`):

| | Qwen3-VL-4B | Gemma-4-12B |
|---|---|---|
| named (n=148): yes-rate none → full caption | 0.02 → 0.16 | 0.05 → 0.02 |
| named: mean L shift, full − none | **+6.1** [5.0, 7.2] | **−1.0** [−2.0, −0.1] |
| named: no→yes flips with full caption | 13.5% | 1.4% |
| named: items whose L rose with the caption | 91% | 43% |
| pushed (n=19): yes-rate none → full | 0.05 → 0.68 | 0.21 → 0.21 |
| pushed: mean L shift | +10.5 [7.6, 13.2] | +3.0 [0.9, 5.3] |
| reference: borrowed absent X, no caption / "There is a X." | 0.11 / 0.21 | 0.13 / 0.16 |

- Qwen treats a true caption that names an absent X almost like the false "There is a X.": it shifts L by about +6 and flips about one in seven to yes. The pushed objects, few as they are, flip two times in three.
- Gemma does not. A caption naming an absent X makes it slightly *more* sure X is absent, the same "test the claim against the image" behaviour as with the false assertion in round 2.
- The no-caption base rates (Qwen 2%, Gemma 5%) are lower than for borrowed absent X (11–13%), because these items were eye-confirmed absent. Mean no-caption L is −15.8 for Qwen.
- n = 19 for pushed, so its CI is wide; the named set carries the comparison.

## Gemma-4-12B-it, round 3

Same experiments, same items (`outputs/gemma-4-12b-it/report_round3/`).

- **Length and filler.** No length effect: the pooled within-item slope is −0.02 per 10 tokens [−0.15, 0.10]. **Filler of any length does nothing** (reductions −0.4 to +0.15, all CIs near 0). Among real captions only unrelated (2.0 [1.3, 2.6]) and nonvisual (0.7 [0.2, 1.2]) shrink the drop; visual and inferable do not. *(Correction 2026-12-19: rerun with eager attention, the visual caption also shrinks the drop slightly, 0.54 [0.08, 0.99]; it was 0.39 [−0.13, 0.91]. Inferable still does not, 0.07 [−0.48, 0.59].)* The asserted caption makes the drop *larger* by 2.4. Nonvisual beats length-matched filler by 0.78 [0.15, 1.40]. The generic "any text" effect seen in Qwen does not appear in Gemma.
- **Gradual object blur.** The asserted caption's push on present X is small (gap 1.8 sharp), stays flat to 1/8 blur (1.5), and **falls to 0** once the object is mostly gone (1/4: 0.36; full: −0.16 [−0.47, 0.14]). This is the opposite of Qwen, where the push grew as the object faded. Gemma only believes "There is a X." when the image still shows X.
- **Whole-image blur.** On absent X the false caption *lowers* L on sharp images (gap −1.3), turns slightly positive only under heavy blur (1.6%: +1.4; 3.2%: +1.7, with yes-rate 0.15 → 0.29), and is negative again on grey (−0.7, yes ≈ 0.6%). For present X the gap peaks at 2.8 at 1.6% blur. Gemma leans on the caption most when the image is degraded but still a scene, like Qwen, but the effect is about 5 times smaller.
- **Grey and inpainting.** Same pattern as Qwen. Blur and grey give the same drop (13.28 vs 13.28) and still-yes (0.32 vs 0.34). Inpainting removes less (drop 11.0; still yes 0.43; 0.22 on the 131 clean items vs 0.15 for blur), and it fails mainly on whole-frame boxes (>60%: still yes 0.34 vs 0.03).
- **Cleaned absent set.** Gemma's false-caption shift stays negative after removing eye-checked present/ambiguous items (−1.68 → −1.80 → −2.20). Flips fall 6.2% → 5.9% → 2.8%. Gemma's few prompt-induced yeses were partly label noise.

## F. Four models side by side (text only + matched erase)

Qwen3-VL-8B-Instruct and Gemma-4-E4B-it were run on text-only and erase. Table from `outputs/compare_models.csv` and `compare_models_fig.png`. Matched set n = 208 present items; erase = blur at 0.2 × box. "Shrink" = drop(no caption) − drop(caption); positive means the caption makes erasing the object matter less. "Text gap" = text-only L(present X) − L(absent X) for the same caption, i.e. how far the caption alone tells present from absent X.

| model | drop, no caption | shrink: visual | inferable | unrelated | nonvisual | answer | asserted | absent yes-rate (none → asserted) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | 13.85 [12.1, 15.7] | 2.17 | 1.93 | 2.62 | 1.99 | 1.28 | 1.31 | 0.11 → 0.21 |
| Qwen3-VL-8B | 13.94 [12.1, 15.9] | 1.18 | 1.54 | 3.31 | 1.23 | −0.58 | −0.85 | 0.14 → 0.24 |
| Gemma-4-E4B | 17.17 [15.0, 19.5] | 1.59 | 2.08 | 2.19 | 1.75 | 3.07 | 3.22 | 0.15 → 0.38 |
| Gemma-4-12B | 13.28 [11.5, 15.1] | 0.20 | −0.23 | 1.00 | 0.11 | −3.46 | −2.07 | 0.13 → 0.16 |

Text gap (visual / inferable / nonvisual caption): Qwen-4B 7.5 / 6.3 / 8.0; Qwen-8B 7.0 / 5.4 / 8.5; Gemma-E4B 3.8 / 3.2 / 4.3; Gemma-12B 5.5 / 2.7 / 6.6. Unrelated captions give a text gap of about 0 in all four, as they should.

What holds across models:
- **The unrelated caption shrinks the drop in every model** (1.0–3.3), even though it carries no information about X. Part of every caption effect is generic: text in the prompt makes the model rely less on the image patch. This matches the filler result in A.
- **Captions that do not mention X** (visual, inferable, nonvisual) shrink the drop by 1.2–2.2 in three of the four models. Gemma-4-12B is the exception, at about 0.
- **"Answer" and "asserted" captions split by size, not by family.** In the two small models (Qwen-4B, Gemma-E4B) they shrink the drop. In the two larger models (Qwen-8B, Gemma-12B) they make it *larger*: once the caption says X is there, removing X from the image is noticed more, as a conflict.
- **Gemma-E4B is the most caption-led.** It has the largest no-caption drop, the largest shrink under answer/asserted, and the worst prompt-induced hallucination (absent yes-rate 0.15 → 0.38).

Caveats: shrink is a difference of two means without its own CI, and the drop CIs are about ±1.8 wide, so differences under about 1 L between models should not be read into. "E4B" is an "effective 4B" model (per-layer embeddings, more raw parameters), so "small vs large" is approximate. One prompt template per model family.

## Round 3 caveats

- Eye checks were made by one annotator (Claude, viewing contact sheets), and verdicts are in `eyecheck/`. "Ambiguous" items are excluded from the hard-absent set and kept, but flagged, in the cleaned PIH table.
- Named candidates come from a noun-matching heuristic, so many are verb or proper-noun uses ("ship", "Hays", "Ford"). These are absent X in the image, but the caption does not really claim them; this makes the named set an *easier* test than the name suggests.
- Pushed candidates were ranked with Qwen-4B and Gemma-12B text-only scores, so they are not independent of those models.
- Filler text is one fixed neutral passage cut to length; other filler could behave differently.
- Inpainting quality was judged on 24 random items plus the 30 items where it disagreed with blur, not on all 208.
- The four-model table uses one prompt template per model family. Shrink has no CI of its own (see section F).

## Round 3 compute

About 7.8 GPU-hours on one GPU per job (short/burst partitions), all jobs completed:

| job | time |
|---|---|
| Qwen-4B round 3 array (filler, gradblur, globalblur, grey) | 55 / 27 / 48 / 23 min |
| Gemma-12B round 3 array (same) | 51 / 21 / 37 / 19 min |
| text-only ranking for pushed candidates (Qwen / Gemma) | 10 / 29 min |
| SAM3 + LaMa inpainting, 208 items + controls | 7 min |
| inpaint scoring (Qwen / Gemma) | 10 / 9 min |
| Qwen3-VL-8B text-only + erase (2 shards) | 4 + 57 + 16 min (~3.7 passes/s) |
| Gemma-4-E4B text-only + erase (2 shards) | 3 + 29 + 7 min (~9 passes/s) |
| hard-absent scoring (Qwen / Gemma) | 2 / 2 min |

