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
  (−1.7). A true claim makes it more sure the object is present (+2.0, and more so when it was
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
