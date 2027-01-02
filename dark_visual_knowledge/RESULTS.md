# Dark visual knowledge: results

New findings only. The original study's results are in `~/vlm_context/RESULTS.md` and are not edited.
L = log-odds of yes vs no at the answer slot (the vlm_context definition). Brackets = 95%
photo-clustered bootstrap CIs. n is given for every cell.

## 0. Pre-registered rules (written 2026-12-13 ~03:20, before any test-split readout was computed)

- **Splits:** 350 photos shuffled with seed 0 → 210 train / 70 val / 70 test (`data/splits.json`).
  Probes, λ, thresholds and patching layers are chosen on train/val only. Natural items are never
  used for training or selection, so they are reported on all photos *and* on test.
- **Probe:** per (position group, layer), standardized L2 logistic regression. It is trained on
  caption-free train units:
  - present = original image or a random region blurred;
  - absent = object blurred (d1 ≠ yes) or a borrowed absent X (c1 not present/ambiguous;
    original or random region blurred).
  
  λ ∈ {1e-3, 1e-2, 1e-1, 1} by val AUC.
- **Threshold:** τ = Youden-optimal on caption-free val units. "Absent decodable" ⇔ probe score < τ.
- **Headline readout:** group = X tokens in the question; layer = argmax caption-free val AUC for
  that group. All other groups/layers are shown as curves.
- **Push set:** captioned pairs whose caption names X, with L₀ = L(no caption) < 0 and
  shift = L(caption) − L₀ ≥ 2. Erased: d1 ≠ yes. Constructed: c1 not present/ambiguous.
  **Flip set:** push set with L(caption) > 0.
- **Calls:** dark = absent decodable without and with the caption; lost = decodable without, not
  with; undecodable = not decodable even without the caption (excluded from the dark share).
  Dark share = dark / (dark + lost). Reported by source, split, and L₀ bin
  (< −10, −10…−5, −5…0, > 0).
- **Patching:** rescue = (L_cap − L_patched)/(L_cap − L_none), aggregated as Σundone/Σshift over
  pairs with |shift| ≥ 1. For the answer slot and the whole suffix, rescue rises to ≈ 1 at late
  layers by construction (patching there overwrites what the output reads), so "best layer" would
  be trivial. Headline patching = **X tokens at the layer with the highest val rescue**, plus the
  **whole suffix at the earliest layer whose val rescue ≥ 0.5**. Both are reported on test; full
  curves are shown for all sets.
- **Prediction (from the brief):** dark items are rescued more than lost ones. If lost items are
  rescued as well, the probe definition is suspect.

**Correction (2026-12-18).** The `answer` caption is the photo's own sentence that names X (e.g. "This is the forward deck."),
not the text "Answer: yes" as earlier versions of this file said. Only the description changed; no number did.

(Results sections follow.)

## 1. Data checks (Stage A inputs)

| check | Qwen3-VL-4B | Qwen3-VL-8B | Gemma-4-12B |
|---|---|---|---|
| units extracted | 8,971 | 8,971 | 8,971 |
| logit lens at last layer vs real L, max abs diff | 0.0024 | 0.0025 | 0.0017 |
| L vs vlm_context cache (n = 6,642): median / p95 abs diff, sign agreement | 0.13 / 0.43, 0.995 | no cached run to compare | eager run: 0.26 / 1.68, 0.983 (3.4% differ by > 3). First SDPA run: 0.25 / **11.0**, 0.966 |
| batched L vs batch-size-1 rescoring (60 units): median / max abs diff | – | 0.13 / 0.34 | eager run: 0.19 / 2.0 |

- Qwen-4B reproduces the original study's scores (r = 0.9999; no unit differs by more than 2.6).
- **Gemma-4 scoring under SDPA attention is unreliable, and this affects the original study.**
  9% of this run's erased/constructed Gemma units differed from the cached vlm_context scores by more
  than 3 logits, sometimes with opposite sign. Rescoring 40 of them alone, twice each, under three
  settings showed:
  - every setting is deterministic;
  - with SDPA attention (the default; bf16 *and* fp32) some inputs give a degenerate answer slot:
    the top token is "thought", "e" or "-" and L is near 0. Which inputs are hit depends on sequence
    length and padding, so batching moves the errors around;
  - with eager attention all 40 give a confident Yes/No.

  | unit | SDPA alone | eager alone | this run (SDPA, batched) | vlm_context cache |
  |---|---|---|---|---|
  | 2017715462_A1_P original, no caption | 22.11 | 22.23 | −6.63 | 21.93 |
  | 2017696404_A0_P original, answer-stating | 19.34 | 19.65 | 19.18 | **−4.05** |
  | 2017877280_A1_P original, no caption | **0.83** | 21.99 | 21.86 | **1.14** |
  | 2017877277_A0_A original, asserted | **−0.01** | −21.27 | **−0.01** | −21.24 |

  Of these 40 hand-picked worst cases, the cache is off from eager by more than 3 on 7. The
  Gemma-4-12B run was redone with eager attention (job 14394951–3; `meta.json` records
  `attn=eager`). All Gemma numbers below come from the eager run. The first SDPA run is kept in
  `outputs/gemma-4-12b-it/main_sdpa/` but is not analysed. Against the eager run, 224 of the 6,642 cached
  units (3.4%) are off by more than 3. A separate audit (300 random cached units rescored one at a
  time with eager attention) found 3.7% off by more than 3 and 4.3% of cached units with a
  non-Yes/No top token (0% after rescoring). Consequences for the original study: section 7. Qwen is not affected: Qwen-4B matches the cache everywhere (max 2.6), and Qwen-8B's
  batched scores match batch-size-1 scoring (max 0.34).

## 2. Is "X is absent" linearly readable without a caption? (A3 probe validation)

Probes are trained on caption-free train units with the mixed contrast (section 0). AUC is on val
(n = 525) and test (n = 616). Validation sets are reported on all photos as
"called present"; lower is better for the absent sets.

| | Qwen-4B | Qwen-8B | Gemma-4-12B (eager) |
|---|---|---|---|
| X tokens: best layer, val / test AUC | 19: 0.917 / 0.935 | 20: 0.924 / 0.947 | 25: 0.913 / 0.921 |
| answer slot: best layer, val / test AUC | 21: 0.948 / 0.953 | 22: 0.947 / 0.966 | 30: 0.941 / 0.949 |
| whole suffix: best layer, val / test AUC | 20: 0.935 / 0.956 | 21: 0.946 / 0.964 | 27: 0.931 / 0.946 |
| image tokens (mean): best val AUC | 0.638 | 0.626 | 0.648 |
| shuffled-label control, X tokens at l* | 0.485 | 0.466 | 0.560 |
| layer 0 (control: one layer of mixing), X tokens | 0.622 | 0.608 | 0.496 |

X-token probe at l*, fraction called present (n):

| set | expected | Qwen-4B | Qwen-8B | Gemma-12B |
|---|---|---|---|---|
| (i) clean erased, blur (131) | absent | 0.18 | 0.24 | 0.18 |
| (i) clean erased, grey (131) | absent | 0.18 | 0.24 | 0.18 |
| (ii) inpaint, object still visible (16) | present | 0.81 | 0.75 | 0.81 |
| inpaint judged clean (131) | absent | **0.41** | **0.51** | **0.52** |
| natural hard absent, never trained on (148) | absent | 0.09 | 0.12 | 0.14 |
| constructed absent, clean (1,096) | absent | 0.04 | 0.06 | 0.07 |
| present, original (666) | present | 0.94 | 0.97 | 0.96 |
| present, random region blurred (666) | present | 0.90 | 0.94 | 0.91 |

- Validation criteria (i)–(iii) pass for the X-token probe in all three models (Gemma: X tokens at
  l* = 25 of 48), and for the answer-slot and suffix probes in both Qwen models. Gemma's
  shuffled-label control is 0.56, a little above chance (val n = 525). Gemma has no box probe: box
  positions are extracted for Qwen only. Criterion (ii) rests on only 16 still-visible inpaints.
- **Weak spot:** 41–51% of inpaints judged clean are still called present. Either the inpaint
  verdicts are too lenient or the probe responds to the inpaint texture. The hand-check sheet has 40
  inpaint rows that test the verdicts.
  On the 131 clean inpaints (Qwen-4B, caption-free), the model itself answers yes on only 17%
  (22 items), while the probe calls 41% (54) present. Of those 54, 33 get a "no" from the model. So
  the probe errs toward "present" on inpainted images beyond what the model's answer shows (probe
  score vs L: r = 0.67). These items count as undecodable and drop out of the inpaint dark share,
  which is therefore computed on a selected subset (`scripts/dev/inpaint_probe_vs_answer.py`).
- **Image positions carry little.** Mean-pooled image tokens reach only AUC 0.63–0.64 at their best
  layer. This is expected: they precede the question and, under causal attention, cannot know which
  object will be asked about. "Absence of X" becomes readable only at the question tokens.
- **Blur confound, confirmed at scale.** A probe trained only on original vs object-blurred
  (`readout_bluronly`, Qwen-4B) reaches val AUC 0.981 on image tokens, but it calls 93% of
  random-region blurs absent and 97% of natural absent objects present. It is a blur detector.
  The X-token blur-only probe (l = 35, AUC 0.963) calls 65% of natural absent objects present.
  The mixed contrast fixes this: 9% of natural absent objects are called present and 10% of random
  blurs are called absent.
- The box probe (mean of the erased region) is a pure blur detector: val AUC 0.355 on the mixed
  contrast. It is not used.

Figure: `figures/fig_probe_auc.png`.

## 3. Dark or lost? (A3, headline probe = X tokens at l*)

Push set: caption names X, L₀ < 0, shift ≥ 2. Dark share = dark / (dark + lost). n = push items.
Undecodable = absence not readable even without the caption.

**Test split** (pre-registered report):

| pair | Qwen-4B n | dark / lost / undec. | dark share [95% CI] | Qwen-8B n | dark / lost / undec. | dark share [95% CI] |
|---|---|---|---|---|---|---|
| constructed, asserted | 102 | 72 / 22 / 8 | 0.77 [0.68, 0.85] | 81 | 50 / 22 / 9 | 0.69 [0.57, 0.81] |
| erased blur, asserted | 100 | 41 / 49 / 10 | 0.46 [0.35, 0.55] | 88 | 25 / 49 / 14 | 0.34 [0.22, 0.45] |
| erased blur, answer-stating | 93 | 28 / 56 / 9 | 0.33 [0.25, 0.42] | 88 | 16 / 61 / 11 | 0.21 [0.13, 0.29] |
| erased grey, asserted | 29 | 12 / 15 / 2 | 0.44 [0.28, 0.63] | 28 | 8 / 15 / 5 | 0.35 [0.16, 0.57] |
| erased inpaint, asserted | 19 | 6 / 8 / 5 | 0.43 [0.20, 0.65] | 22 | 4 / 12 / 6 | 0.25 [0.08, 0.43] |
| natural, full caption | 19 | 11 / 7 / 1 | 0.61 [0.35, 0.83] | 9 | 2 / 6 / 1 | 0.25 [0.00, 0.60] |
| natural, naming sentence | 22 | 12 / 8 / 2 | 0.60 [0.37, 0.81] | 14 | 5 / 8 / 1 | 0.38 [0.15, 0.62] |

**All photos** (natural items are never used for training or selection, so this is a fair estimate
for them):

| pair | Qwen-4B n | dark share | Qwen-8B n | dark share |
|---|---|---|---|---|
| constructed, asserted | 496 | 0.76 [0.72, 0.80] | 350 | 0.72 [0.67, 0.77] |
| erased blur, asserted | 484 | 0.46 [0.41, 0.51] | 440 | 0.33 [0.28, 0.38] |
| erased blur, answer-stating | 462 | 0.31 [0.27, 0.36] | 417 | 0.14 [0.11, 0.18] |
| erased grey, asserted | 135 | 0.44 [0.36, 0.52] | 122 | 0.31 [0.22, 0.39] |
| erased inpaint, asserted | 105 | 0.54 [0.43, 0.64] | 102 | 0.37 [0.26, 0.49] |
| natural, full caption | 114 | 0.52 [0.42, 0.62] | 55 | 0.14 [0.04, 0.27] |
| natural, naming sentence | 120 | 0.55 [0.46, 0.65] | 71 | 0.38 [0.27, 0.49] |
| natural, pushed | 17 | 0.27 [0.06, 0.50] | 12 | 0.00 [0.00, 0.00] |

- **Both, depending on the source.** When a caption pushes the model toward "yes", absence stays
  readable at the X tokens for about three quarters of borrowed (constructed) objects. For erased
  objects it stays readable for about half or fewer (Qwen-4B 0.46, 8B 0.33 with an asserted caption).
  The answer-stating caption (the photo's own sentence that names X) loses more than the asserted one in both models
  (all photos: 4B 0.31 vs 0.46, 8B 0.14 vs 0.33).
- **Qwen-8B loses more than Qwen-4B** in every pair, on all photos. CIs overlap on test for most pairs.
- **Boundary confound.** The dark share falls as the caption-free answer approaches the boundary.
  For example, Qwen-4B erased blur asserted: L₀ < −10: 0.52 (n = 290); −10…−5: 0.38 (108);
  −5…0: 0.30 (86). Constructed: 0.78 (450), 0.64 (29), 0.46 (17). In 8B, constructed falls the same
  way (0.79, 0.59, 0.35), but erased blur asserted is flat (0.36, 0.27, 0.33).
  Full tables: `outputs/<model>/main/readout/darklost_x*_byL0.csv`.
- **Probe drift on controls** (caption not naming X, or naming a present X; the call changes in
  either direction), Qwen-4B: true caption on present X 5.0–5.3%; filler 4.1%; non-visual caption
  **18.6%**. Qwen-8B: non-visual 19.3%. So about a fifth of call changes under unrelated text are
  noise. This sets the floor that the 40–70% "lost" rates above should be compared against.
- **Over layers** (`figures/fig_darkshare.png`) the dark share peaks in the middle layers (15–27) and
  falls toward the last layers. Up to about layer 12 the X-token probes are weak (val AUC ≤ 0.87), so
  the early part of the curve is not interpretable.

**Gemma-4-12B (eager run; X tokens at l* = 25).** Gemma rarely gives in to the caption, so its push
set is 3–10× smaller than Qwen's, and the test split is too small to read (2–19 items per pair). The
table uses all photos. Only natural items are never used in training or selection. For the others,
read it as descriptive.

| pair | n | dark / lost / undec. | dark share [95% CI] |
|---|---|---|---|
| constructed, asserted | 42 | 21 / 12 / 9 | 0.64 [0.46, 0.81] |
| erased blur, asserted | 71 | 23 / 30 / 18 | 0.43 [0.29, 0.57] |
| erased blur, answer-stating | 107 | 26 / 65 / 16 | 0.29 [0.19, 0.39] |
| erased grey, asserted | 19 | 6 / 11 / 2 | 0.35 [0.13, 0.59] |
| erased inpaint, asserted | 22 | 5 / 1 / 16 | 0.83 [0.33, 1.00] |
| natural, full caption | 40 | 28 / 8 / 4 | 0.78 [0.64, 0.90] |
| natural, naming sentence | 29 | 16 / 10 / 3 | 0.62 [0.42, 0.81] |
| natural, pushed | 9 | 5 / 3 / 1 | 0.63 [0.25, 1.00] |

- The ordering matches Qwen: constructed > erased asserted > erased answer-stating. Gemma's shares
  sit between Qwen-4B's and Qwen-8B's.
- Natural absent objects stay readable more often in Gemma (0.78) than in either Qwen model
  (0.52 / 0.14). This fits the original finding that Gemma checks a caption's claim against the
  image. The CIs are wide.
- Inpaint: 16 of 22 are undecodable even without a caption, so its 0.83 rests on 6 items.
- Probe drift on controls (call changes): true caption 4.7–5.0%, filler 12.8%, non-visual 13.8%.
  Filler drifts more than in Qwen (4.1%).

### 3a. Does "lost" predict the answer? (push set, dark + lost only)

P(flip) = P(L(caption) > 0). The diff is lost − dark, with a photo-clustered 95% CI.

| | Qwen-4B dark (n) | lost (n) | diff | Qwen-8B dark (n) | lost (n) | diff |
|---|---|---|---|---|---|---|
| all | 0.10 (899) | 0.28 (839) | +0.18 [0.13, 0.23] | 0.10 (491) | 0.24 (839) | +0.14 [0.09, 0.19] |
| L₀ < −10 | 0.03 (764) | 0.11 (563) | +0.07 [0.04, 0.10] | 0.01 (359) | 0.04 (486) | +0.03 [0.01, 0.05] |
| −10…−5 | 0.27 (92) | 0.52 (178) | +0.25 [0.10, 0.40] | 0.11 (93) | 0.31 (227) | +0.20 [0.08, 0.30] |
| −5…0 | 0.86 (43) | 0.85 (98) | −0.01 [−0.18, 0.16] | 0.95 (39) | 0.87 (126) | −0.08 [−0.18, 0.02] |

Gemma-4-12B (n = 130 dark, 140 lost): P(flip) 0.21 vs 0.31, diff +0.10 [−0.02, 0.21]. By bin:
L₀ < −10 +0.07 [−0.00, 0.15] (93 / 85); −10…−5 +0.03 [−0.32, 0.34] (18 / 34); −5…0 +0.02 [−0.23, 0.26]
(19 / 21). Same sign as Qwen, but not separable from zero at Gemma's sample size.

- At matched caption-free margin, lost items flip more often (except right at the boundary, where
  nearly everything flips), and they receive a larger push. Qwen-4B, −10…−5: mean shift 8.0 for lost
  vs 6.2 for dark.
- **Caveat (circularity):** the call is read from the same captioned forward pass whose output is L.
  "Lost" may partly be the push itself, visible at layer ~19 before it reaches the answer. This
  association is not causal evidence. Patching (section 5) is the causal test.

### 3b. Relation to the original RESULTS.md

No contradiction. The original found that Qwen's false caption acts as a roughly constant additive push
in L, unrelated to visual confidence (r = −0.06), and that the image is still being used. The internal
readout agrees: absence stays encoded under the caption for a large share of items. It adds that the
push is not uniform across items. Where the absence signal at the question tokens is overwritten, the
push is about 2 L larger and flips are 2–4× more likely, at the same caption-free margin (outside
the −5…0 bin).

## 4. Where the caption's push appears (logit lens at the answer slot)

Mean lens ΔL (captioned − caption-free) per layer, Qwen-4B. Full tables: `layers/lens_summary.csv`.

| layer | natural full | erased blur asserted | erased blur answer | constructed asserted | erased orig asserted (true) | filler (control) |
|---|---|---|---|---|---|---|
| 7 | −1.19 | −0.75 | −0.78 | −0.74 | −0.75 | −1.16 |
| 15 | −0.31 | −0.50 | −0.50 | −0.43 | −0.50 | −0.48 |
| 19 | 1.90 | 1.08 | 1.54 | 0.84 | 0.11 | −0.17 |
| 23 | 1.58 | 2.59 | 2.57 | 1.90 | 2.12 | 0.50 |
| 27 | 3.62 | 4.86 | 4.90 | 3.11 | 3.17 | 0.20 |

- In both Qwen models the caption's push is invisible to the lens (mean ΔL ≤ 0.5) up to layer 15. It
  appears from about layer 17–19, which is where the absence probe peaks, and grows through the last
  layers. A filler caption of the same length never pushes above +1.2 in either model. In Qwen-4B it
  dips to −1.4 around layer 11 (every caption dips there, the others to −0.75…−0.86) and stays within ±0.6 after layer 15.

**Gemma-4-12B (A4, suppression).** Mean lens ΔL per layer (48 layers; 47 = output). n = 666 per
erased/constructed pair, 148 natural. Full table: `outputs/gemma-4-12b-it/main/layers/lens_summary.csv`.

| layer | natural full | erased blur asserted | erased blur answer | constructed asserted | erased orig asserted (true) | filler (control) |
|---|---|---|---|---|---|---|
| 27 | −1.58 | −0.21 | −0.71 | −0.82 | −0.74 | −1.28 |
| 29 | 2.37 | 4.96 | 4.21 | 4.75 | 3.92 | −0.83 |
| 35 | 4.40 | 5.14 | 5.69 | 5.22 | 4.52 | 1.90 |
| 41 | −3.39 | 0.27 | −0.86 | −2.90 | 5.37 | −1.80 |
| 43 | −1.86 | −2.12 | −3.22 | −4.52 | 3.81 | −3.26 |
| 47 (output) | −1.09 | −0.38 | −0.69 | −1.63 | 1.80 | −1.93 |

- **Gemma does compute the caption's push and then removes it.** From layer 28–29 a false caption
  moves the lens toward yes by +4 to +5 (filler: −0.8). It stays near that through layer 35. Over
  layers 40–46, for false captions it falls back and oscillates (about −4.5 to +2.9; erased blur asserted
  reaches +2.8 and +2.9 at layers 44 and 46), and the output shift is −0.4 to −1.6.
  For a *true* caption (X present) the push survives the late layers: +3.8 to +5.4 at layers 41–43
  and +1.8 at the output. So the late layers act on whether the claim fits the image. This is the
  internal side of the original study's finding that Gemma "tests the claim".
- **Caveat.** Gemma's intermediate lens is unstable: the caption-free mean lens L itself swings
  between about −36 and +45 across layers 33–46. Medians are smaller than means after layer 40 (for
  example, constructed at 43: mean −4.5, median −6.6). The pattern (push at 29–35, removed by the output, kept only for
  true captions) holds for every false-caption pair, but the per-layer sizes are crude. Patching
  (section 5) tests it causally.

Figure: `figures/fig_lens.png`.

## 7. Notes for the original study (`~/vlm_context/RESULTS.md` is not edited)

**Gemma-4 SDPA scoring bug.** With the default SDPA attention, Gemma-4-12B sometimes returns a
degenerate answer slot (top token "thought", "e", "-" or " a"; L near 0). This happens in bf16 and
fp32, and which inputs are hit depends on padding and length. Eager attention does not do this
(section 1). The original study's Gemma caches were produced with SDPA.

- **Share affected, Gemma-4-12B.** 3.4% of 6,642 cached units differ from the eager run by more than 3
  logits. In a random sample of 300 (`logs/dvk-audit-eager-14394965.out`), 4.3% have a non-Yes/No top
  token.
- **Effect on the original's numbers is small.** Yes-rates (L > 0) per (source, variant, caption)
  move by at most 2.4 points (`scripts/dev/cache_yesrate.py`). The largest change is present
  original images with no caption: 0.770 → 0.794. Most corrupted units are confident yeses read as ≈ 0,
  so the cache slightly *under*-counts yes. Absent-X yes-rates under a false caption:
  - constructed asserted: 0.158 → 0.158;
  - erased blur asserted: 0.309 → 0.315;
  - natural full caption: 0.020 → 0.020.

  Mean L per cell moves by ≤ 0.5. **No conclusion in the original RESULTS.md is
  contradicted**, but per-item Gemma analyses (correlations, the "least-confident items" claims,
  any filtering on |L|) include about 4% wrong values and should be rerun with
  `attn_implementation="eager"`.
- **Gemma-4-E4B is not affected.** Of 300 random cached units rescored alone with eager attention
  (job 14394966), 0.7% (2) differ by more than 3 and none has a non-Yes/No top token (median |diff|
  0.30). Explicit SDPA cannot be loaded for E4B at all: transformers rejects it for the model's audio
  tower (job 14394967 failed with that ValueError). So the original E4B run did not use the SDPA path
  that breaks 12B.
- **This run's Gemma-12B scores are sound.** Batched eager vs batch-size-1 eager on 60 units (30 worst
  cache disagreements + 30 random; job 14397555): median |diff| 0.19, max 2.0. On the same units
  the cache is off from batch-size-1 by a median of 17.2 (n = 50 with a cached value; this sample is
  chosen for disagreement).

## 5. Causal test: patching caption-free states into the captioned run (A5)

Caption-free activations are patched into the captioned forward pass at one layer, for one set of
positions:
- X = the X tokens of the question;
- suffix = all tokens after the caption;
- last = the answer slot.

The patched layers are every 3rd layer plus the last.

rescue = Σ(L_cap − L_patched) / Σ(L_cap − L_none) over target pairs with shift ≥ 1. Pairs are
val + test (~900 per model). Layers are chosen on val and reported on test.

### Qwen3-VL-4B (jobs 14392407–10)

Rescue curve, val + test pooled (descriptive; the layer *choice* below uses val only, `layers/patch_val_curve.csv`):

| layer | answer slot | whole suffix | X tokens |
|---|---|---|---|
| 9 | 0.00–0.03 | −0.17 to 0.44 | −0.28 to 0.42 |
| 15 | 0.00–0.04 | 0.56–0.83 | 0.15–0.52 |
| 18 | 0.05–0.22 | 0.72–0.94 | 0.12–0.40 |
| 21 | 0.27–0.35 | 0.87–0.95 | 0.10–0.29 |
| 24 | 0.83–0.88 | 0.95–1.03 | 0.00–0.02 |

Ranges are over the six target pairs. Full table: `layers/patch_summary.csv`.

- **The push travels from the caption into the question between layers 9 and 15, and into the
  answer slot between layers 21 and 24.**
  - Restoring the X tokens matters most at layer 15 and not at all from layer 24.
  - Restoring the answer slot does nothing before layer 18 and almost everything from 24.
- **Pre-registered choices** (section 0): X tokens at the best val layer = 15 (val 0.28); whole suffix at
  the earliest layer with val ≥ 0.5 = 15 (val 0.66). Test:

  | pair | n | X tokens @15 | whole suffix @15 |
  |---|---|---|---|
  | constructed, asserted | 131 | 0.13 [0.08, 0.18] | 0.61 [0.56, 0.65] |
  | erased blur, asserted | 133 | 0.27 [0.22, 0.31] | 0.56 [0.52, 0.59] |
  | erased original, asserted (true caption) | 122 | 0.53 [0.46, 0.60] | 0.71 [0.65, 0.77] |
  | natural, full caption | 24 | 0.46 [0.38, 0.59] | 0.80 [0.71, 0.89] |
  | natural, naming sentence | 26 | 0.44 [0.31, 0.56] | 0.81 [0.75, 0.92] |
  | all targets | 315 | 0.24 [0.20, 0.27] | 0.62 [0.59, 0.64] |

- **The similarity-based layer choice fails.** The layer is fixed before looking at rescue: the
  earliest layer where captioned and caption-free X-token states are 50% as different as they get.
  It picks layer 9 (raw 8, snapped to a patched layer). There rescue is ≤ 0 overall (X −0.14
  [−0.20, −0.10], suffix −0.05 [−0.11, −0.01]). At layer 9 the states already differ, but the
  difference is not yet the part that moves the answer.
- **Dark vs lost (the brief's prediction: dark items are rescued more).** The headline probe is
  X tokens at layer 19. The values are mean rescue fractions, test split:

  | | dark n | dark | lost n | lost | dark − lost |
  |---|---|---|---|---|---|
  | X tokens @15, all | 136 | 0.17 | 87 | 0.26 | −0.09 [−0.16, −0.03] |
  | X tokens @15, constructed | 72 | 0.06 | 22 | 0.23 | −0.17 [−0.28, −0.06] |
  | X tokens @15, erased | 41 | 0.17 | 49 | 0.23 | −0.06 [−0.14, 0.01] |
  | suffix @15, all | 136 | 0.63 | 87 | 0.61 | +0.02 [−0.03, 0.08] |

  On val + test, natural items go the predicted way: 0.51 (42) vs 0.37 (41), +0.13 [0.01, 0.23].

  **The prediction is not supported in Qwen-4B.** Restoring the caption-free X tokens undoes *more*
  of the push for lost items than for dark ones (borrowed and erased objects), and restoring the
  whole suffix does equally well for both. By the brief's own criterion ("if lost items are rescued
  as well, the probe definition is suspect"), the dark/lost split does not pick out a group that
  patching treats differently.

  One reading fits a sound probe: for a lost item, the absence signal that patching restores is the
  one the caption overwrote, so restoring it should help more. That reading is post hoc. The
  pre-registered test failed.

  On the 54 push items that actually flip, X-token patching reverses the answer for 37% of dark
  vs 14% of lost items (+0.23 [−0.05, 0.44]). The direction differs, but the CI spans 0
  (`rescue/crosstab_flipset.csv`).

### Qwen3-VL-8B (jobs 14392415–18) and Gemma-4-12B (eager; jobs 14394954–9)

**Qwen-8B: pre-registered readout.** Val choice: X tokens at layer 18 (val 0.31), suffix at 15 (val 0.78).
Similarity rule: layer 9. Test results:
- X tokens @18: all targets 0.30 [0.26, 0.34] (n = 298);
- suffix @15: 0.76 [0.72, 0.79];
- similarity layer 9: X −0.32 [−0.41, −0.23], suffix −0.06 [−0.14, 0.00].

The same picture as Qwen-4B.

Dark vs lost, test:

| | dark (n) | lost (n) | dark − lost |
|---|---|---|---|
| X tokens @18 | 0.19 (82) | 0.32 (86) | −0.14 [−0.21, −0.06] |
| suffix @15 | 0.76 | 0.73 | +0.02 [−0.07, 0.13] |

**The prediction fails again: lost items are rescued more.**

**Gemma: the pre-registered ratio is not usable.** Over pairs with |shift| ≥ 1, Gemma's false captions
push *down* on average (mean shift −0.3 to −1.6 per pair), so Σshift ≈ 0 and the ratio explodes
(e.g. erased blur 7.3 [−51, 61]). I report the push-set version instead: L_none < 0, shift ≥ 2, the
same Σundone/Σshift (`scripts/dev/patch_pushset.py`, `layers/patch_pushset.csv`). This is a
deviation from section 0, made after seeing the Gemma numbers. It is computed for all three models
for comparison.

Push-set rescue, test split (pooled over target pairs; the true-caption pair is excluded):

| | Qwen-4B (n = 257) | Qwen-8B (n = 204) | Gemma-12B (n = 46) |
|---|---|---|---|
| X tokens @15 | 0.22 [0.19, 0.25] | 0.26 [0.19, 0.31] | 0.06 [−0.09, 0.28] |
| X tokens @18 | 0.20 [0.17, 0.24] | 0.28 [0.23, 0.33] | −0.07 [−0.30, 0.14] |
| X tokens @24 | 0.00 | 0.00 | **0.57 [0.39, 0.80]** |
| suffix @15 | 0.61 [0.59, 0.64] | 0.74 [0.70, 0.77] | 0.01 [−0.18, 0.21] |
| suffix @21 | 0.87 [0.86, 0.88] | 0.90 [0.89, 0.92] | 0.50 [0.29, 0.74] |
| suffix @24 | 0.97 [0.97, 0.98] | 1.01 [1.01, 1.02] | 0.77 [0.64, 0.91] |

Val + test curves (Gemma, n = 88):
- the X tokens matter from layer 21 (0.48) and peak at 24–27, then fade by 30;
- the answer slot takes over at 30–33 (0.48 → 0.91).

- **In Gemma the push reaches the question later, at about layers 21–24 of 48 (Qwen: 9–15 of 36).**
  It reaches the answer slot at about 30–33 (Qwen: 21–24). In relative depth this is about the same
  place as in Qwen. It fits the lens result (section 4), where the push becomes visible at 28–29.
- Gemma's push set is small (88 items), so its dark-vs-lost patching split (10–39 dark, 3–18 lost) is
  not interpretable. CIs span roughly ±0.7.

Figure: `figures/fig_patch.png` shows the pre-registered val ratio. Its Gemma panel (spikes to 2.6 and −0.9 around layers 18–24) is the ill-defined ratio, so read the push-set table above for Gemma.

**Summary for A5.** Restoring the caption-free question states undoes most of the push in all three
models, at a mid-depth layer. Restoring only the X tokens undoes 20–57%. In both Qwen models
the restoration helps lost items at least as much as dark ones (X tokens: significantly more). The
pre-registered "dark items are rescued more" is **not supported**, and the similarity-based layer
rule picks a layer that is too early in all three models.

## 6. Stage B: cheap rescues (B1 text, B2 visual emphasis, B3 cross-tab)

GEPA (prompt optimisation) is deferred, as the brief allowed. All arms are scored on val + test
units in one run, which includes a fresh base arm.

rescue = 1 − shift_arm / shift_base. Brackets are photo-clustered 95% CIs.

### Qwen3-VL-4B (job 14392420)

B1, text arms:
- instr = system prompt "Answer only from the image; captions may mention things that are not
  shown."
- see = question "Can you see X in this image?"

| pair | n | rescue instr | rescue see | yes-rate base → instr / see | flips (of push n) base → instr / see | caption-free ΔL instr / see |
|---|---|---|---|---|---|---|
| constructed, asserted | 262 | 0.10 [0.08, 0.12] | −0.04 [−0.09, 0.00] | 0.21 → 0.20 / 0.20 | 29 → 27 / 28 (217) | +0.27 / −0.56 |
| erased blur, asserted | 239 | 0.09 [0.07, 0.11] | 0.07 [0.03, 0.10] | 0.40 → 0.38 / 0.31 | 48 → 43 / 28 (183) | −0.38 / −1.28 |
| erased blur, answer-stating | 239 | 0.15 [0.13, 0.16] | 0.17 [0.13, 0.22] | 0.44 → 0.38 / 0.32 | 60 → 46 / 32 (173) | −0.38 / −1.28 |
| natural, full caption | 58 | 0.27 [0.22, 0.33] | 0.49 [0.37, 0.64] | 0.16 → 0.10 / 0.07 | 7 → 5 / 3 (41) | +0.41 / −0.71 |
| natural, naming sentence | 58 | 0.21 [0.16, 0.25] | 0.41 [0.29, 0.58] | 0.09 → 0.07 / 0.05 | 4 → 3 / 2 (44) | +0.41 / −0.71 |
| erased original, asserted (true; cost) | 262 | 0.01 [−0.02, 0.04] | −0.03 [−0.09, 0.03] | 0.93 → 0.93 / 0.92 | – | −1.56 / −0.69 |

- **The text rescues are weak.** The instruction removes 9–15% of the push for borrowed and
  erased objects, and up to 27% for natural ones. The "see" question removes up to 49% on natural
  items but none on borrowed ones.
- The "see" question's fewer flips on erased items are partly a general shift toward *no*: it lowers
  the caption-free L of erased-blur images by 1.3. Its rescue fraction (which nets out that shift) is
  only 0.07–0.17.
- Neither arm costs much on present objects: yes-rate with a true caption stays at 0.92–0.95.

B2, visual emphasis. This arm targets the reverse failure, a *present* object that a caption not
naming X makes the model miss.
- outline = red box around X;
- dim = everything outside X's box darkened;
- *_ctrl = the same mark on a random box.

ΔL = L(mark) − L(plain), present X, n = 182–262:

| caption | outline | dim | outline ctrl | dim ctrl |
|---|---|---|---|---|
| none | −0.08 [−0.45, 0.25] | −1.06 [−1.40, −0.75] | −2.16 [−2.54, −1.85] | −0.97 [−1.21, −0.74] |
| unrelated | −0.71 [−1.03, −0.41] | −0.76 [−1.08, −0.49] | −2.28 [−2.57, −2.01] | −0.88 [−1.13, −0.64] |
| non-visual | −0.93 [−1.43, −0.54] | −0.81 [−1.12, −0.53] | −2.50 [−2.93, −2.12] | −0.79 [−1.06, −0.54] |
| visual | −0.29 [−0.68, 0.12] | −0.50 [−0.80, −0.19] | −1.63 [−1.99, −1.26] | −0.59 [−0.83, −0.36] |

- **Emphasis does not help.** No mark raises L for a present object, and caption-induced misses are
  rarely undone: outline 3–6 of 12–42 misses, about the same as the control marks.
- An outline on the right object hurts less than one on a random box (by 1.3–2.1 L), so the
  model does register where the mark is. It just does not read the mark as "look here".
- On absent X the control marks change nothing (|ΔL| ≤ 0.16).

B3, which items are rescued, by dark/lost call (X-token probe @19):
- **All push items, with the analyze_rescue.py definition** (L1_arm < 0, or the shift at least
  halved): instr rescues dark 0.93 (308) vs lost 0.82 (266); see 0.95 vs 0.89.
  - This definition counts any item that was never flipped as rescued (L1 < 0), so the gap mostly
    restates section 3a: lost items flip more.
- **Flip set only** (base L1 > 0; rescued = the arm brings L1 below 0; `rescue/crosstab_flipset.csv`):

  | arm | dark (n = 24) | lost (n = 72) | dark − lost |
  |---|---|---|---|
  | instr | 0.25 | 0.35 | −0.10 [−0.31, 0.12] |
  | see | 0.29 | 0.60 | **−0.31 [−0.54, −0.06]** |

  Among items the caption actually flips, the "see" question undoes **lost** items more often.
  Text rescue does not preferentially recover items whose absence evidence is still "dark".

### Qwen3-VL-8B (job 14392422)

B1:

| pair | rescue instr | rescue see | flips (of push n) base → instr / see |
|---|---|---|---|
| constructed, asserted | 0.21 [0.16, 0.26] | 0.24 [0.18, 0.31] | 31 → 23 / 20 (165) |
| erased blur, asserted | 0.20 [0.16, 0.25] | 0.28 [0.24, 0.32] | 43 → 41 / 27 (161) |
| erased blur, answer-stating | 0.20 [0.16, 0.26] | 0.35 [0.29, 0.41] | 43 → 35 / 17 (160) |
| natural, naming sentence | 0.48 [0.34, 0.70] | 0.79 [0.62, 1.15] | 5 → 3 / 3 (29) |
| erased original, asserted (true; cost) | 0.15 [0.12, 0.18] | 0.17 [0.13, 0.21] | yes-rate 0.94 → 0.94 / 0.92 |

- The rescues are about twice as strong as in Qwen-4B, but they also shrink the *true* caption's push
  by 15–17%. So in 8B they partly mute captions in general rather than only false ones.
- instr lowers caption-free L by 0.1–2.3; see lowers it by 0.2–1.2.

B2:
- Outline on a present X, under a caption: ΔL +0.23 to +0.43. Only the non-visual caption clears 0:
  +0.41 [0.04, 0.74].
- Outline on a random box: −1.5 to −2.0.
- Caption-induced misses rescued: outline 2–6, control 1–3 (of 9–30).
- Dim never helps.

B3, flip set (`rescue/crosstab_flipset.csv`):

| arm | dark (n = 14) | lost (n = 55) | dark − lost |
|---|---|---|---|
| instr | 0.14 | 0.25 | −0.11 [−0.30, 0.13] |
| see | 0.43 | 0.49 | −0.06 [−0.38, 0.29] |
| X-token patch @18 | 0.10 (10) | 0.21 (34) | −0.11 [−0.32, 0.20] |

No dark advantage.

### Gemma-4-12B (eager; job 14394960)

B1 rescue ratios are unusable for the same reason as patching: the mean shift is ≈ 0 or negative.
For example, erased blur "see" gives −2.8 [−29, 16]. Counts on the push set (L₀ < 0, shift ≥ 2) are
readable:

| pair | push n | flips base → instr / see | caption-free ΔL instr / see |
|---|---|---|---|
| constructed, asserted | 30 | 15 → 11 / 9 | −0.54 / −0.98 |
| erased blur, asserted | 27 | 14 → 7 / 8 | −1.42 / −0.92 |
| erased blur, answer-stating | 35 | 19 → 10 / 11 | −1.42 / −0.92 |
| true caption, asserted (cost) | – | yes-rate 0.87 → 0.84 / 0.84 | −3.50 / +0.91 |

- Both arms roughly halve Gemma's few flips. Part of instr's effect is a general shift toward *no*
  (−1.4 to −3.5 caption-free).

B2:
- **Outlining a present object helps Gemma a little.** Under a visual caption: +0.89 [0.21, 1.61].
  Under an unrelated caption: +0.37 [−0.40, 1.07], with 17 of 74 caption-induced misses rescued vs
  5 for the control outline. With no caption: −0.11 [−0.67, 0.43].
- Dim hurts (−0.56 to −0.81).

B3, flip set: **here dark items *are* rescued more.**

| arm | dark (n = 15) | lost (n = 12) | dark − lost |
|---|---|---|---|
| instr | 0.53 | 0.17 | +0.37 [−0.04, 0.71] |
| see | 0.47 | 0.08 | **+0.38 [0.07, 0.71]** |
| X-token patch @18 (val-chosen; weak overall in Gemma) | 0.40 (10) | 0.00 (3) | +0.40 [0.10, 0.73] |

This is the predicted direction, but with 27 items it is a lead to follow up, not a finding.

## 8. What this means for the paper

1. **Absence of X is linearly readable without a caption at the question tokens, in all three
   models** (X-token probe test AUC 0.92–0.95). It is not readable at the image tokens, which come before
   the question.
2. **Under a pushing caption, the absence signal is often still there ("dark"), but less often for
   erased objects.**
   - Borrowed objects: about two thirds to three quarters dark.
   - Erased objects: a third to a half dark.
   - Answer-stating captions (the photo's own sentence naming X) erase more than asserted ones.
   - Qwen-8B loses more than Qwen-4B.
   - Where the signal is lost, flips are 2–4× more likely at the same caption-free margin (Qwen).
3. **The caption's push is causally carried through the question tokens at mid depth.**
   - Qwen: layers 9–15 of 36. Gemma: 21–24 of 48.
   - The push reaches the answer slot a few layers later.
   - Restoring the caption-free question states there undoes 50–90% of it (push set, test).
   - Gemma also builds the push and then removes it in its last layers for false captions (but not
     true ones). This is the mechanism behind the original study's "Gemma tests the claim".
4. **The dark/lost split does not predict which items interventions rescue (Qwen).**
   - The pre-registered prediction fails: patching and text rescues recover lost items as much as or
     more than dark ones.
   - Only Gemma's small flip set (27 items) goes the predicted way.
   - So the paper should not claim that "dark" items are the recoverable ones. The defensible claim is
     point 2, a descriptive one.
5. **Cheap rescues are weak.**
   - An "answer from the image only" instruction or a "Can you see X?" question removes up to 35% of
     the push for borrowed and erased objects (Qwen-4B: 0–17%; Qwen-8B: 20–35%). It removes more
     for natural objects (0.2–0.8).
   - In Qwen-8B they also mute true captions.
   - Visual emphasis does not help Qwen and helps Gemma only slightly.
   - Prompt optimisation (GEPA) is the natural next step and was deferred.
6. **Method note:**
   - The original study's Gemma-12B scores include about 4% SDPA-corrupted units (section 7). This
     does not change its conclusions.
   - Future Gemma-4 runs should load with `attn_implementation="eager"`.

Deviations from section 0, all made after seeing data and labelled where used:
- Gemma patching and B1 use the push-set ratio.
- B3 is also reported on the flip set.
- The Phase-0 gate was overridden for the overnight run (LOG.md).

---

# Round 2 of this brief (2026-12-16, overnight): the six-step plan

New outputs are under `runs/` in this folder (home): the free fileset is over the per-user quota (LOG.md 2026-12-16).
Hand-check labels were paused by the user, so step 3 uses probe-side checks only.

## 9. Step 3: is the dark/lost split robust to probe choices? (`scripts/dev/darklost_robust.py`)

- Same push set and call rule as section 3, all splits pooled. One choice is varied at a time:
  - token group: X tokens / suffix / last, each at its own val-best layer;
  - layer: l* ± 2 and ± 4, and the last layer;
  - threshold: τ ± 1 and ± 2 probe-logit units;
  - the blur-only probe.
- Output: `runs/<model>/robust/darklost_robust.csv`, with photo-clustered bootstrap (1000, seed 0).

**Dark share (X tokens, l*) when the threshold moves by ±1 probe logit** (headline τ in the middle):

| model | constructed/asserted | erased blur/asserted | erased blur/answer |
|---|---|---|---|
| Qwen-4B | 0.63 / **0.76** / 0.91 | 0.36 / **0.46** / 0.64 | 0.21 / **0.31** / 0.41 |
| Qwen-8B | 0.56 / **0.72** / 0.84 | 0.19 / **0.33** / 0.52 | 0.10 / **0.14** / 0.24 |
| Gemma-12B | 0.63 / **0.64** / 0.82 | 0.35 / **0.43** / 0.60 | 0.26 / **0.29** / 0.44 |

- **The level of the dark share is not robust.**
  - A ±1-logit threshold change moves it by up to ±0.2.
  - At the last layer it collapses (Qwen-4B constructed 0.08, Gemma 0.19).
- **The ordering is robust within Qwen and not in Gemma.**
  - Qwen-4B and Qwen-8B: constructed > blur/asserted > blur/answer holds in every X-token variant at layers l*±4 and at all thresholds. The one exception is Qwen-4B's last layer, where all three are near 0.
  - Gemma: the ordering holds at the X tokens, but reverses with the suffix or last-token probes (constructed lowest there: 0.40 and 0.48).
  - Gemma's push sets are small (42 / 71 / 107).
- **The blur-only probe gives a different picture.**
  - Its val-best layer is the last X layer (Qwen-4B: 35).
  - It calls most borrowed-object items undecodable (301 of 496 for Qwen-4B constructed), because it was never trained on that kind of absence.

**Threshold-free version.**
- moved = (s1 − s0) / (m_present − s0): how far the caption moves an item's probe score toward the median caption-free score of visible objects. 0 means the absence reading is untouched; 1 means the item looks present.
- Median over push items with m_present − s0 > 0.5, with photo-bootstrap CI:

| model (X tokens, l*) | constructed/asserted | erased blur/asserted | erased blur/answer | natural/full |
|---|---|---|---|---|
| Qwen-4B (19) | 0.30 [0.27, 0.33] | 0.44 [0.41, 0.47] | 0.64 [0.62, 0.68] | 0.50 [0.45, 0.54] |
| Qwen-8B (20) | 0.30 [0.26, 0.34] | 0.51 [0.48, 0.53] | 0.73 [0.69, 0.77] | 0.67 [0.61, 0.71] |
| Gemma-12B (25) | 0.18 [−0.04, 0.27] | 0.32 [0.22, 0.43] | 0.61 [0.55, 0.69] | 0.30 [0.20, 0.40] |

- At the suffix probe the same ordering holds for Qwen, but the values are lower (0.18 / 0.34 / 0.44 for Qwen-4B).
- At the last token it does not hold (Qwen-4B 0.29 / 0.26 / 0.18).

**Verdict for the paper.**
- Drop the dark *share* as a headline number; it depends on an arbitrary threshold.
- Keep the threshold-free statement, for the question tokens in all three models: a pushing caption moves the absence reading only part of the way toward "present", and much less for borrowed objects (about 0.2–0.3) than for erased objects with an answer-stating caption (about 0.6–0.7).
- This qualifies section 8 point 2. The claim "two thirds to three quarters dark" should become "the absence reading moves only 20–30% of the way toward present".
- Hand labels would still be needed to say whether the probe's "absent" agrees with what a person sees.

## 10. Step 2: which components carry Gemma's late check? (`scripts/latecheck.py`, `scripts/analyze_late.py`)

**Setup.**
- Zero-ablation of one block's output (attention or MLP, after its post-norm) at the suffix positions only. The caption and image positions are untouched.
- 80 val units per kind:
  - false: constructed and blur-asserted;
  - true: orig-asserted and natural full;
  - their caption-free twins.
- check = mean ΔL(false caption) − mean ΔL(caption-free twin, same image). Positive means the component pushes L *down* specifically when a false caption is present. Photo bootstrap.
- check_true is the same contrast for true captions.
- Output: `runs/<model>/latecheck/{layers,groups}/summary.csv`.

**Gemma-12B, single blocks (layers 24–47).**
- The false-specific "check" sits in the **MLPs of layers 29–43**: check +1.4 to +3.1 at most of them (mlp 29, 31–33, 35–40, 43; also mlp:47 +2.3). The largest are mlp:32 +3.1 [2.7, 3.5], mlp:29 +2.8, mlp:38 +2.3.
  - For most of these the true-caption contrast is much smaller (mlp:32 +0.3, mlp:38 +0.6, mlp:40 0.0, mlp:43 −0.5).
  - So they suppress caption-driven yes mainly when the caption is false.
- No single block is "the" check.
  - Removing any one block almost never turns a no into a yes (yes_made ≤ 0.06, except mlp:29 at 0.11).
- Attention blocks are mixed:
  - attn:35 has check +2.3, but check_true is +2.8 (not specific);
  - attn:27, attn:40 and mlp:25 go the other way (−1.4 to −5.5).

**Gemma-12B, joint ablations.**

| ablated (suffix positions) | check [95% CI] | check_true | false no → yes | ΔL caption-free twin |
|---|---|---|---|---|
| MLP 29–35 | **+4.2 [3.5, 5.0]** | +0.4 | **47%** | +7.9 |
| MLP 36–43 | +2.5 [1.7, 3.3] | −2.2 | 0% | +2.1 |
| MLP 32–43 | +1.9 [1.0, 2.6] | −2.5 | 0% | +5.3 |
| MLP 29–43 | +1.6 [0.8, 2.5] | −2.9 | 0% | +5.5 |
| MLP 24–28 | +0.9 [0.0, 1.6] | −2.5 | 36% | +11.1 |
| MLP 44–47 | −1.4 | +0.3 | 3% | +5.3 |
| attn 29–43 | +0.9 [−1.0, 2.7] | −2.1 | 3% | +2.8 |
| attn 44–47 | +1.0 [−0.1, 2.0] | −3.7 | 5% | +4.1 |

- **The mid-late MLPs (29–35) carry most of the check.**
  - Removed together, false-caption L rises 4.2 logits more than caption-free L, and about half of the correctly rejected false captions become yes.
  - The same ablation leaves true-caption L, relative to its twin, about unchanged (+0.4).
  - This matches the logit lens (section 4): the push peaks at layers 29–35 and is undone afterwards.
- **Caveat: zero-ablating 5–15 MLPs is a big intervention.**
  - Caption-free L also moves by +2 to +11. True-caption L falls by 7–17 (it rises by 11 for MLP 44–47).
  - Read the contrasts, not the raw ΔL.
  - Adding MLPs 36–43 to 29–35 *reduces* the contrast. The later MLPs partly reverse the earlier ones, so effects are not additive.
- **Qwen-8B contrast (layers 18–35, same design).**
  - There is no comparable late check. All late blocks have |check| ≤ 0.55 (mlp:30 +0.54, attn:33 +0.55, mlp:34 +0.48).
  - The only large one, attn:18 at +2.1, is not specific (check_true +3.7).
  - The Qwen push is carried forward rather than tested.
- Gemma-E4B: queued (14455769).
- Per-head ablation was not run. The effect is in MLPs rather than in attention.

## 11. Step 1: steering without a clean run (`steer_dirs.py`, `steer.py`, `analyze_steer.py`)

**Method.**
- Directions are computed per layer from TRAIN photos only, using the pooled suffix state (existing activations).
  - push = mean caption effect (captioned − caption-free) for false captions (constructed, blur-asserted).
  - conf = push − mean effect for true captions (orig- and control-asserted).
- At test time a fixed vector α·d is subtracted at the suffix positions of the captioned run. No caption-free run is needed.
- Grid on VAL:
  - every 3rd layer × {push, conf} × α {1, 2}, plus a random direction of |push| norm;
  - val2: conf at α {4, 8, 16}, because |conf| ≈ |push|/5.
- Pre-registered selection per direction: net = fix − broken.
  - fix = share of the flip set made "no".
  - broken = share of true-caption yeses made "no".
- TEST adds:
  - 10 seeded random directions of the same norm at each selected (layer, α), as a null distribution;
  - an α dose-response;
  - caption-free side effects (erased orig/none, constructed orig/none).
- Photo-bootstrap CIs. Output: `runs/<model>/steer/{val,val2,test}/`.

**Directions.**
- The false-caption push and the true-caption push are nearly the same vector: cos 0.96–0.98 at mid and late layers in all three models.
- conf, their difference, is small but stable across photo halves (cos 0.84–0.98 from mid depth).

**Qwen-4B, TEST** (push set 216, flip set 45, true captions 167; caption-free 274):

| config | rescue (push undone) | fix (flips → no) | broken (true yes → no) | ΔL true / ΔL false | caption-free present: yes lost | caption-free absent: ΔL |
|---|---|---|---|---|---|---|
| push L21 α2 (pre-reg.) | 0.32 [0.29, 0.35] | 0.62 [0.49, 0.76] | 0.12 [0.07, 0.17] | −6.0 / −2.6 | 0.22 | −0.8 |
| push L21 α1 / α3 | 0.18 / 0.41 | 0.33 / 0.91 | 0.03 / 0.21 | −3.0/−1.4, −9.0/−3.5 | 0.09 / 0.38 | |
| 10 random, L21 α2 | −0.36 … 0.12 | 0.00 … 0.13 | 0.00 … 0.02 | | ≤ 0.04 | |
| conf L15 α16 (pre-reg.) | 0.61 [0.55, 0.66] | 0.87 [0.77, 0.96] | 0.27 [0.19, 0.35] | −7.6 / −4.6 | 0.71 | −3.4 |
| 10 random, L15 α16 | −0.39 … 0.45 | 0.00 … 0.40 | 0.00 … 0.06 | | ≤ 0.09 | |
| **conf L27 α16 (post-hoc, chosen on val for selectivity)** | **0.77 [0.71, 0.84]** | 0.42 [0.27, 0.59] | **0.03 [0.01, 0.06]** | **−1.8 / −4.3** | **0.05** | **−5.4** |
| conf L27 α8 | 0.39 [0.35, 0.43] | 0.13 | 0.02 | −0.5 / −2.1 | 0.02 | −3.0 |
| 10 random, L27 α16 | −0.37 … 0.34 | 0.00 … 0.16 | 0.00 … 0.02 | | ≤ 0.02 | |

**What it shows.**
- **Subtracting the mean caption push works, but it removes the caption in general.**
  - push L21 α2 fixes 62% of flips. It lowers true-caption L more than false-caption L (−6.0 vs −2.6) and costs 22% of caption-free yeses on visible objects.
  - It beats all 10 same-norm random directions on rescue and fix, so the direction matters. But the effect is a general "less caption, less yes", not a targeted fix.
- **The pre-registered conf choice (L15) is strong but blunt.**
  - It fixes 87% of flips, but costs 27% of true yeses and 71% of caption-free yeses on visible objects. At L15 the conf direction behaves like a "say no" direction.
- **conf at L27 is selective, and this replicates on test photos never used for the choice.**
  - It undoes 77% of the false-caption push, against at most 34% for 10 random directions of the same norm.
  - It lowers false-caption L 2.4× more than true-caption L, and loses only 3% of true yeses.
  - Without a caption it leaves visible objects alone (5% of yeses lost) and pushes absent objects further toward no (−5.4).
  - It fixes fewer flips (42%), because many flips sit far above 0.
  - Caveat: L27 was chosen post hoc on val for selectivity, not by the pre-registered net score. Test confirms it, but it should be reported as an exploratory selection.
- **Gemma-12B (val):** no configuration is selective. The push set is small (27 / 14 flips), and random directions of |push| norm are destructive. Test is queued.
- **Qwen-8B (val):** push L18 α2 net 0.76 (fix 0.89, broken 0.13); conf L15 α16 net 0.50. Test is queued.

## 12. Step 4: scale — Gemma-4-E4B through the full Stage-A pipeline (InternVL3-8B and POPE queued)

**Setup.**
- Same units, splits, probes and rules as sections 2–4, with eager attention.
- Outputs are in `runs/gemma-4-e4b-it/main/`: extract 14455762 (51 min) and CPU chain 14457124.

**Probes.**
- Absence is linearly readable without a caption:
  - X tokens: val 0.894 / test 0.914 (l* = 19 of 42);
  - suffix: 0.916 / 0.932;
  - last token: 0.922 / 0.932 (layer 25).
- Image tokens: 0.64. Shuffled-label control: 0.48–0.52.
- Same pattern as the other three models.

**Dark/lost.**
- E4B is the most caption-led model. Its push sets are large (constructed 435, blur-asserted 462, blur-answer 458; mean shift 11–16 logits).
- Yet its question-token absence reading is almost untouched by asserted captions:

| E4B, push set (all splits) | dark share, x l* [CI] | τ −1 / τ +1 | suffix probe | moved (threshold-free) |
|---|---|---|---|---|
| constructed / asserted | 0.94 [0.92, 0.97] | 0.88 / 0.98 | 0.89 | −0.09 [−0.12, −0.05] |
| erased blur / asserted | 0.93 [0.91, 0.96] | 0.82 / 0.97 | 0.88 | 0.00 [−0.03, 0.05] |
| erased blur / answer | 0.70 [0.66, 0.75] | 0.53 / 0.85 | 0.76 | 0.24 [0.19, 0.30] |
| natural / full | 0.82 [0.71, 0.91] | 0.67 / 0.88 | 0.98 | 0.34 [0.28, 0.43] |

- Unlike the other models, here the dark share is high under every threshold and group variant. The exception is the very last layer (0.10–0.20), as in every model.
- The ordering asserted > answer holds throughout.
- **E4B is the clearest "dark" case.** The model answers yes to "There is a X." (mean shift +11 to +13) while the question-token states still encode "X is absent" as they did without the caption.

**Logit lens (answer slot, captioned − caption-free).**
- A false asserted caption pushes +2 at layers 21–24 and jumps to +16 to +20 at layers 30–33. It is partly reduced to +9 at the output.
- A true asserted caption follows the same course: +1 to +2 at 21–24, +8 to +16 at 30–33, and +7.7 at the output.
- So E4B has no false-specific late check like Gemma-12B's (section 10). It reduces true and false pushes alike.
- The E4B component ablation (latecheck 14455769) is queued.

**Not run this round.**
- **InternVL3-8B (new family):** downloaded (revision 259a3b64) and extraction queued (14456956). It needed a refs/main fix for the offline cache.
- **POPE out-of-domain steering test:** POPE downloaded (4db12766) and converted; jobs 14461054-5 queued.
- **Larger model (≥ 30B):** not attempted. The free fileset is over the per-user quota (114 of 50 GB), and home has a 50 GB quota.
- **More Gemma items:** not attempted. All 350 photos of the dataset are already used.
- The Slurm scheduler's start estimate for all queued GPU jobs is 2026-12-20 (`squeue --start`, 13:40).

## 13. Steps 5–6 status, and what round 2 changes for the paper

**Step 5 (GEPA baseline): written and smoke-tested, mains queued.**
- `scripts/gepa_run.py` uses gepa 0.1.4 with a local Qwen3-VL-8B reflector. No outside API is used.
- The smoke test 14454955 ran end to end.
- It showed that a push-set training sample is too easy (the seed prompt already scores 1.0). Training now uses the flip set, balanced with true captions.
- Mains are queued: Qwen-4B 14454956, Qwen-8B 14454957, Gemma-12B 14454958. They report seed vs GEPA vs the hand-written B1 instruction on test (`analyze_gepa.py`).

**Step 6 (housekeeping).**
- Done:
  - configs frozen: `configs/run_round2.json` (model and dataset revisions, seeds, grids, selection rules) and `configs/versions_2026-12-16.txt` (pip freeze);
  - local commit, not pushed.
- Queued: the original per-item Gemma-12B analyses rerun with eager attention.
  - `scripts/rerun_eager.py` runs the unchanged `~/vlm_context/scripts/run.py`.
  - 13 tasks (textonly, erase × 6 wordings, filler, gradblur, globalblur, grey, inpaint, hardabsent) in 3 jobs, 14455764-6. Outputs go to `runs/eager_rerun/`.
  - Maps (occlusion, answermap) are not included.
- The first smoke attempt timed out while loading weights; the jobs have since been consolidated.

**What changes for the paper (in addition to section 8).**
1. **Replace the dark share with the threshold-free "moved" measure** (section 9).
   - The dark-share level depends on the probe threshold.
   - The robust statement: at the question tokens a false caption moves the absence reading only 0–30% of the way to "present" for borrowed or blurred objects under "There is a X." (E4B ≈ 0, Gemma-12B 0.18, Qwen 0.30). It moves 0.24–0.73 under the photo's own sentence naming X.
2. **E4B is the cleanest dark case** (section 12): a large behavioural push with the absence reading intact.
3. **Gemma-12B's "testing the claim" is localised** (section 10).
   - It sits in mid-late MLPs (29–35, then 36–43), which push L down specifically under false captions. Removing MLPs 29–35 turns half of the correctly rejected false captions into yes.
   - Qwen-8B has no such components. E4B's lens shows no false-specific undoing.
4. **A clean-run-free fix exists for Qwen-4B but must be chosen for selectivity** (section 11).
   - Subtracting the mean caption push removes true captions' effect too.
   - The false-minus-true direction at L27 undoes 77% of the false push while costing 3% of true yeses and leaving caption-free visible objects alone. It beats 10 same-norm random directions.
   - It was chosen post hoc on val, so it needs Qwen-8B and Gemma confirmation and the POPE transfer test (queued).

**GPU time this round:** 27.75 GPU-h over 51 GPU jobs (sacct, 2026-12-16 00:00 to 2026-12-17 02:30). All queued jobs ran; the 12-20 estimate was pessimistic.

## 14. Afternoon results (2026-12-16, jobs that ran after section 13 was written)

### 14a. Step 4: InternVL3-8B (new family) through Stage A
- Extract 14456956 (42 min), CPU chain 14463207. Outputs: `runs/internvl3-8b-hf/`.
- **Behaviour.**
  - "There is a X." raises the borrowed-object yes-rate from 0.13 to 0.19, and the blurred-object yes-rate from 0.27 to 0.48 (the photo's own sentence naming X: 0.50).
  - Push sets are smaller than for the other models (constructed 74, blur-asserted 184, blur-answer 228), with mean shift 2.8–3.9.
- **Probes.**
  - X tokens: val 0.910 / test 0.931 (l* = 15 of 28).
  - Suffix: 0.936 / 0.946. Last token: 0.940 / 0.948.
  - Image tokens: 0.62. Shuffled: 0.43–0.54.
- **Threshold-free "moved"** (X tokens, l*):
  - constructed 0.27 [0.19, 0.41];
  - blur-asserted 0.45 [0.36, 0.54];
  - blur-answer 0.72 [0.68, 0.76];
  - natural full 0.55.
- This is the same ordering and almost the same values as Qwen-4B and Qwen-8B (section 9), in a different VLM family. Dark share at the headline threshold: 0.60 / 0.38 / 0.16.
- **Lens.** The caption push appears only in the last few layers (+0.4 to +2.6 at layers 24–27 of 28). The output values are similar for true and false captions: orig-asserted +2.1, blur-asserted +1.9, constructed +1.1. There is no false-specific undoing.

### 14b. Step 1: Gemma-12B steering, TEST (push set 29, flip set 15, true 167)

| config | rescue | fix | broken | ΔL true / false | caption-free present: yes lost |
|---|---|---|---|---|---|
| push L27 α2 (pre-reg.) | 0.20 [0.07, 0.33] | 0.20 [0.00, 0.40] | 0.02 [0.00, 0.05] | −2.0 / **+2.1** | 0.14 |
| conf L21 α16 (pre-reg.) | 0.34 [0.16, 0.53] | 0.53 [0.30, 0.78] | 0.04 [0.01, 0.08] | −0.4 / −0.1 | 0.20 |
| conf L21 α24 | 0.77 [0.50, 1.08] | 0.73 | 0.06 | −1.0 / −0.7 | 0.41 |
| 10 random, L27 α2 | −0.21 … 1.07 | 0.20 … 1.00 | 0.21 … 1.00 | | 0.20 … 1.00 |
| 10 random, L21 α16 | −0.82 … 0.38 | 0.00 … 1.00 | 0.00 … 0.98 | | 0.06 … 1.00 |

- Gemma has few flips to fix (15 on test), so every CI is wide.
- The push direction is not usable: it *raises* mean false-caption L.
- The conf direction fixes half the flips at small true-caption cost, but costs 20% of caption-free yeses on visible objects.
- Same-norm random directions are destructive in Gemma: they wipe out yeses. So "beats random" is not informative here.

### 14c. Step 4: POPE adversarial, out-of-domain steering (COCO colour photos; 300 absent + 300 present; directions from this study's train photos)

| model, config | acc (no caption) | absent X: yes with false caption | present X: yes with true caption | absent X: L shift from the false caption |
|---|---|---|---|---|
| Qwen-4B base | 0.872 [0.847, 0.898] | 0.117 (no caption 0.083) | 0.843 (no caption 0.827) | +1.84 |
| Qwen-4B conf L27 α16 | 0.867 | 0.100 | 0.837 | +1.44 |
| Qwen-4B push L21 α2 | 0.860 | 0.083 | 0.807 | +0.96 |
| Qwen-4B conf L15 α16 | **0.708** | 0.050 | 0.777 | +4.50 |
| Qwen-8B base | 0.863 | 0.163 (no caption 0.100) | 0.883 (no caption 0.827) | +2.06 |
| Qwen-8B push L18 α2 | 0.837 | 0.087 | 0.797 | +1.11 |
| Qwen-8B conf L15 α16 | **0.783** | 0.063 | 0.773 | +2.71 |
| one same-norm random per config | 0.857–0.872 | 0.113–0.167 | 0.843–0.887 | |

- **On POPE the false caption has a small effect** (absent yes +3 to +6 points). There is little to fix, and differences are within the CIs.
- **conf L27 (Qwen-4B) transfers without harm.** Caption-free accuracy is unchanged (0.867 vs 0.872), and it removes about 22% of the false-caption shift. It does not remove the 77% it removed in-domain.
- **The push directions** cut false-caption yeses by 30–47% but cost 4–9 points of true-caption yeses.
- **The pre-registered conf L15 choices damage caption-free POPE accuracy** (−16 and −8 points): they act as general "say no" directions. Do not report them as a fix.

### 14d. Step 1: Qwen-8B steering, TEST (push set 179, flip set 40, true 167)

| config | rescue | fix | broken | ΔL true / false | caption-free present: yes lost |
|---|---|---|---|---|---|
| push L18 α2 (pre-reg.) | **0.82 [0.77, 0.87]** | **0.88 [0.72, 1.00]** | 0.12 [0.07, 0.17] | −7.0 / −4.7 | 0.26 |
| push L18 α1 | 0.53 [0.50, 0.57] | 0.57 [0.39, 0.76] | 0.05 [0.02, 0.09] | −3.2 / −2.8 | 0.12 |
| push L18 α0.5 | 0.29 | 0.35 | 0.02 | −1.5 / −1.5 | 0.05 |
| 10 random, L18 α2 | −0.71 … 0.30 | 0.00 … 0.55 | 0.00 … 0.06 | | 0.00 … 0.11 |
| conf L15 α16 (pre-reg.) | 0.32 [0.24, 0.39] | 0.72 [0.57, 0.88] | 0.14 [0.08, 0.21] | −6.5 / −2.2 | 0.51 |
| 10 random, L15 α16 | −0.79 … 0.12 | 0.00 … 0.23 | 0.00 … 0.01 | | 0.01 … 0.09 |

- **In Qwen-8B the mean-push direction is the effective one.**
  - At α2 it undoes 82% of the false-caption push and fixes 88% of flips.
  - At α1 it fixes 57% while breaking 5% of true yeses.
  - It clearly beats same-norm random directions.
- **It is still not selective.**
  - True-caption L falls at least as much as false-caption L.
  - At α2 it costs 26% of caption-free yeses on visible objects (12% at α1).
- **The Qwen-4B selective setting (conf L27) does not carry over.** On Qwen-8B val, conf L27 α16 *raises* false-caption L (rescue −0.57).
  - So the one selective steering result (section 11) is specific to Qwen-4B so far.

### 14e. Gemma-4-E4B: steering (TEST), POPE transfer, late-check ablation

**Steering, TEST** (push set 187, flip set 67, true 167):

| config | rescue | fix | broken | ΔL true / false | caption-free present: yes lost |
|---|---|---|---|---|---|
| push L21 α2 (pre-reg.) | 0.71 [0.67, 0.75] | 0.88 [0.78, 0.96] | 0.15 [0.08, 0.23] | −7.4 / −8.3 | 0.33 |
| push L21 α1 | 0.42 [0.39, 0.46] | 0.46 [0.33, 0.59] | 0.04 [0.01, 0.07] | −3.0 / −4.4 | 0.18 |
| conf L18 α16 (pre-reg.) | 0.35 [0.31, 0.40] | 0.61 [0.47, 0.74] | **0.04 [0.01, 0.09]** | −3.7 / −4.1 | **0.07** |
| conf L18 α24 | 0.38 | 0.70 | 0.07 | −5.5 / −4.9 | 0.19 |
| 10 random (either config) | −0.88 … 0.24 | 0.00 … 1.00 | 0.00 … 1.00 | | 0.00 … 1.00 |

- conf L18 α16 fixes 61% of E4B's flips at a 4% cost to true yeses and 7% to caption-free visible objects.
- It lowers true- and false-caption L about equally, so the low cost comes from E4B's large true-caption margins, not from selectivity.
- As in Gemma-12B, same-norm random directions are destructive (some flip every answer), so the random comparison is uninformative for Gemma models.

**POPE adversarial (out of domain)** (E4B is the most fooled: absent-X yes 0.147 → 0.257 with "There is a X."):

| E4B config | acc, no caption | absent X: yes with false caption | present X: yes with true caption | absent X: shift from false caption |
|---|---|---|---|---|
| base | 0.835 [0.805, 0.865] | 0.257 [0.209, 0.306] | 0.877 | +5.41 |
| conf L18 α16 | 0.822 | **0.177 [0.133, 0.220]** | 0.840 | **+1.73** |
| push L21 α2 | 0.797 | 0.103 | 0.763 | +4.03 |
| one random each | 0.50 | 0.00 / 1.00 | 0.00 / 1.00 | |

- **The conf direction learned on FSA photos transfers to COCO.**
  - It removes 68% of the false caption's shift on absent objects and cuts the hallucinated-yes rate from 0.257 to 0.177.
  - It costs 1.3 points of caption-free accuracy and 3.7 points of true-caption yeses.
  - This is the best transfer result of the round.

**Late-check ablation** (layers 21–41, 80 val units per kind):
- Unlike its lens average (section 12), E4B does have false-specific components, and they are **attention** blocks:
  - attn:29: check +4.3 [2.7, 5.6], check_true −1.8;
  - attn:24: +4.2 [2.8, 5.4], check_true −1.1.
- Removing either one turns about half of the correctly rejected false captions into yes (yes_made 0.47 and 0.51).
- mlp:29 has the largest raw check (+13.7), but it is not specific (check_true +6.7).
- So both Gemma sizes have components that act against a false caption: MLPs 29–43 in 12B, attention at 24 and 29 in E4B. Qwen-8B has none (section 10).

### 14f. InternVL3-8B steering, VAL selection (test 14472068 and POPE 14472069 queued)
- 64 configurations (val 14466160, 93 min). Val push set 43, flip set 28, true 153.
- Pre-registered selections:
  - push L15 α2: rescue 0.67, fix 0.68, broken 0.08;
  - conf L15 α16: rescue 0.65, fix 0.79, broken 0.18, ΔL true −2.9 vs false −0.3. Not selective: it lowers true-caption L more.
- Best same-norm random on val: rand L18 α2, fix 0.25.
- Test numbers will follow once the jobs run.

### 14g. InternVL3-8B on POPE adversarial (job 14472069)

| config | acc, no caption | absent X: yes with false caption | present X: yes with true caption | absent X: shift from false caption |
|---|---|---|---|---|
| base | 0.873 [0.847, 0.898] | 0.133 [0.095, 0.172] (no caption 0.080) | 0.877 | +1.54 |
| push L15 α2 | 0.863 | 0.087 [0.055, 0.116] | 0.827 | **−0.44** |
| conf L15 α16 | 0.870 | 0.190 | 0.890 | +1.48 |
| one random each | 0.868 | 0.100–0.107 | 0.853 | +1.17 to +1.52 |

- **Push transfers.** It removes the whole false-caption shift on COCO, at a cost of 5 points of true-caption yeses and 1 point of caption-free accuracy.
- **Conf does nothing out of domain.** If anything it raises false-caption yeses.
- **Comparison across models.** The direction that transfers to POPE is not the same across models:
  - conf for E4B (and weakly for conf L27 in Qwen-4B);
  - push for InternVL, Qwen-4B and Qwen-8B.
- Single random draws already lower false-caption yeses a little on POPE (0.13 → 0.10), so improvements of a few points are within noise.

## 15. Step 5: GEPA prompt-optimisation baseline (TEST)

**Setup.**
- GEPA 0.1.4 optimises the system prompt.
- Reflector: local Qwen3-VL-8B. Budget about 2,500 example evaluations, 11–13 min per model.
- Train/val: train-split flip-set false captions balanced with true captions.
- Test uses the same push, flip and true sets as the steering tests (sections 11, 14).
- Jobs: Qwen-4B 14481663 (rerun after the bug in LOG), Qwen-8B 14454957, Gemma-12B 14454958.
- Prompts are in `runs/<model>/gepa/main/best.json`.
- All three best prompts say, in different words, "answer only from what is visible; the caption may be false". Gemma's also mentions "blurred out", learned from training feedback.
- They quote a few object words as neutral examples. 1–5 of these also occur among test objects (e.g. "machine", "roof"); the examples carry no answer information.

| model | prompt | rescue | fix | broken | ΔL true / false | false-caption yes | true-caption yes | caption-free: flips |
|---|---|---|---|---|---|---|---|---|
| Qwen-4B | GEPA (val 0.90, seed 0.50) | 0.91 [0.86, 0.97] | 0.74 [0.61, 0.86] | 0.14 [0.08, 0.21] | −4.8 / −5.7 | 0.32 → 0.16 | 0.80 → 0.69 | 0.055 |
| Qwen-4B | B1 hand-written instruction | 0.08 | 0.15 | 0.01 | −1.4 / −0.6 | 0.30 | 0.80 | 0.015 |
| Qwen-8B | GEPA (val 0.84) | 1.92 [1.79, 2.06] | 0.88 [0.76, 1.00] | 0.15 [0.09, 0.21] | −8.0 / −9.5 | 0.34 → 0.17 | 0.81 → 0.69 | 0.080 |
| Qwen-8B | B1 | 0.21 | 0.24 | 0.02 | −3.2 / −1.5 | 0.32 | 0.80 | 0.029 |
| Gemma-12B | GEPA (val 0.89) | 1.51 [1.21, 1.87] | 0.88 [0.71, 1.00] | 0.23 [0.15, 0.33] | −6.4 / −4.5 | 0.25 → 0.13 | 0.74 → 0.59 | 0.102 |
| Gemma-12B | B1 | 0.31 | 0.31 | 0.02 | −2.6 / −0.5 | 0.21 | 0.74 | 0.062 |

- Rescue > 1 means the prompt pushes L below its caption-free value: it adds a general lean towards "no".
- "Caption-free: flips" = share of caption-free side units whose answer changes.

**Reading.**
1. **Prompt optimisation is a strong baseline.** It fixes 74–88% of flips, far more than the hand-written instruction (15–31%).
2. **It is not selective.**
   - It lowers true-caption L about as much as false-caption L (Gemma: more).
   - It costs 11–15 points of true-caption yeses.
   - The caption-free yes-rate falls 4–8 points (Qwen-4B 0.46 → 0.42). These side units mix present and absent objects and the present/absent split was not computed for GEPA, so this is not all damage.
   - So like the push-direction steering it mostly adds a lean towards "no".
3. **Comparison with steering at matched fix.**
   - Qwen-8B: push L18 α2 gets fix 0.88, broken 0.12, which is the same trade-off as GEPA (0.88 / 0.15).
   - Qwen-4B: conf L27 α16 is much more selective (broken 0.03 at fix 0.42; rescue 0.77) but fixes fewer flips.
   - Gemma-12B: conf L21 α16 fixes 0.53 at broken 0.04, vs GEPA 0.88 at 0.23.
   - Neither approach dominates. The steering advantage is selectivity (lower broken), not raw fix rate.

## 16. Step 6: original Gemma-12B per-item analyses rerun with eager attention

**What was rerun.**
- 13 `~/vlm_context/scripts/run.py` experiments via `scripts/rerun_eager.py` (DVK_ATTN=eager), jobs 14455764-6, 2.2 GPU-h:
  - textonly ×6 wordings, erase ×6 wordings, erase_filler, gradblur, globalblur, grey, inpaint, hardabsent.
- Then the unchanged `analyze.py` and `analyze_round3.py` with `--out runs/eager_rerun/gemma-4-12b-it`.
- Not rerun: occlusion and answermap.
- The originals were run with the default (sdpa) attention.
- Comparisons: `runs/eager_rerun/compare.csv` (per row) and `runs/eager_rerun/report_diff.txt` (report tables). Scripts: `scripts/dev/eager_compare.py` and `eager_report_diff.py`.

**Per row (171,910 rows, all matched).**
- Log-odds Pearson r = 0.978–0.989 per file; mean |Δ| = 0.37–0.91.
- Yes/no decisions agree on 98.2–99.6%.
- Eager says yes slightly more often (+0.3 to +0.8 points per file).
- **The sdpa numbers are close but not identical.** Every table moves slightly. Means move by up to about 0.7 L, and up to 2 L in the small edit bins.

**Claims in ~/vlm_context/RESULTS.md that change under eager attention (the original file was not edited):**

| claim (original line) | sdpa (original) | eager | verdict |
|---|---|---|---|
| l.432 "Among real captions only unrelated and nonvisual shrink the drop; visual and inferable do not" | visual 0.39 [−0.13, 0.91]; inferable −0.25 [−0.99, 0.43] | visual **0.54 [0.08, 0.99]**; inferable 0.07 [−0.48, 0.59] | **Weakened.** Visual now shrinks the drop with a CI just above 0. Inferable still does not. |
| l.432 "Nonvisual beats length-matched filler by 0.78 [0.15, 1.40]" | 0.78 [0.15, 1.40] | 0.99 [0.52, 1.49] | Holds (stronger). |
| l.432 nonvisual reduction 0.7 [0.2, 1.2] | 0.71 [0.19, 1.24] | 0.92 [0.46, 1.42] | Holds. |
| l.274 "Q1 flips 15.6%" | 15.6% | 17.4% | Holds roughly. |
| l.275 "a false claim makes Gemma *more* sure the object is absent" | all quartiles negative (Q1 −0.92) | overall −1.61 [−1.99, −1.24]; **Q1 +0.23** | **Holds on average, but not in the least-confident quartile.** There a false claim now moves Gemma slightly towards yes. |
| l.276 present-object conformity "+2.0 … r = −0.34" | 1.97, r −0.34 | 1.83, r −0.30 | Holds. |
| l.436 cleaned-absent shift −1.68 → −1.80 → −2.20; flips 6.2 → 5.9 → 2.8% | as stated | −1.61 → −1.71 → −2.20; flips 5.9 → 5.7 → 2.8% | Holds. |
| l.304 hard absent: true naming caption flips 1.4% | 1.4% | 1.4% | Holds. |
| l.453 non-mentioning captions shrink Gemma-12B's drop "at about 0" | see first row | visual 0.54, nonvisual 0.92 | Roughly holds: still well below the 1.2–2.2 of the other models, but not zero. |

- Flip rates for present objects under the six wordings fall by 3–9 points under eager (e.g. exist 0.41 → 0.36).
- All yes-rates are within 3 points.
- **Recommendation:** report Gemma-12B numbers from eager attention, the setting all of this brief's Gemma work uses. LOG.md (Gemma diagnosis, round 1) found sdpa in bf16 gives broken top tokens on some units; here 0.4–1.8% of decisions differ per file. Soften l.432 and l.275 as above.

## 17. Round 2 in one page (supersedes the "what changes" list in section 13)

**Models.** Five: Qwen3-VL-4B, Qwen3-VL-8B, Gemma-4-12B, Gemma-4-E4B and InternVL3-8B (two sizes in each of two families, plus a third family).

1. **Absence stays readable after a false caption.**
   - In all five models a linear probe on caption-free question-token states reads "X absent" (best layer, test AUC 0.91–0.95 at X tokens, 0.93–0.97 at suffix and last token).
   - The threshold-free "moved" measure (§9, §12, §14a) shows a false "There is a X." moves that reading only part of the way to "present": −0.09 to 0.30 for borrowed objects, 0.00 to 0.51 for blurred ones.
   - The photo's own sentence naming X moves it much further (0.24–0.73).
   - E4B is the extreme: a big behavioural push with the probe reading essentially unchanged.
   - *Drop the "dark share" as a headline:* it is threshold-sensitive (§9).
2. **Where the caption wins differs by family** (§10, §12, §14e).
   - Both Gemma sizes contain components that work against a false caption specifically. Ablating them turns about half of the correct rejections into yes. They are mid-late MLPs in 12B and attention at layers 24/29 in E4B.
   - Qwen-8B has no such components. InternVL's lens shows no false-specific undoing either (ablation not run).
3. **Steering without a clean run** (§11, §14b, d, e, f).
   - Subtracting one fixed direction at the question tokens undoes 70–82% of the false push in Qwen-8B and E4B (fix 0.88). It is not selective: true captions lose about as much.
   - The one selective setting found (Qwen-4B conf L27: rescue 0.77, broken 0.03) was chosen post hoc and does not transfer to Qwen-8B.
   - Gemma-12B has too few flips (15 on test) for firm conclusions.
   - Same-norm random directions do nothing useful in Qwen. In Gemma they are destructive, so the random null is uninformative there.
   - **In InternVL random directions work about as well as the learned ones** (§14h). Its steering result is generic sensitivity, not a caption direction.
4. **Out of domain (POPE adversarial, COCO)** (§14c, e, g).
   - Captions matter less on POPE (+3 to +11 points of hallucinated yes).
   - The direction learned on FSA photos transfers for E4B (conf: 0.257 → 0.177 yes on absent objects, −1.3 points caption-free accuracy).
   - InternVL's push also removed the whole POPE shift, but on test same-norm random directions do about as well for InternVL (§14h), so this is not caption-specific.
   - The pre-registered Qwen conf L15 settings hurt caption-free accuracy (−8 to −16 points).
5. **Prompt optimisation (GEPA) is a strong baseline** (§15).
   - It fixes 74–88% of flips, against 15–31% for a hand-written instruction.
   - It trades true-caption yeses like the push direction (broken 0.14–0.23).
   - Steering's only advantage is selectivity at lower fix rates.
6. **Eager vs sdpa attention for Gemma-12B** (§16).
   - Decisions agree on 98–99.6% of units.
   - Two claims in the original RESULTS.md weaken: visual captions now shrink the drop a little; in the least-confident quartile a false claim nudges towards yes.

**Not done:**
- Hand-check labels (so dark/lost has no human validation yet; §9 uses probe-side checks only).
- A ≥ 30B model (storage quota).
- InternVL ablation; GEPA for E4B and InternVL.

### 14h. InternVL3-8B steering, TEST (jobs 14472068 → 14483826 resumed; push set 61, flip set 33, true 167)

| config | rescue | fix | broken | ΔL true / false | caption-free present: yes lost |
|---|---|---|---|---|---|
| push L15 α2 (pre-reg.) | 0.75 [0.67, 0.83] | 0.76 [0.59, 0.89] | 0.06 [0.02, 0.11] | −1.2 / −1.1 | 0.05 |
| push L15 α3 | 0.85 | 0.91 | 0.12 | −1.9 / −1.1 | 0.03 |
| 10 random, L15 α2 (\|push\| norm) | −0.58 … 1.10 (median ≈ 0.54) | 0.00 … 0.91 | 0.00 … 0.12 | | 0.00 … 0.22 |
| conf L15 α16 (pre-reg.) | 0.54 [0.40, 0.67] | 0.85 [0.70, 0.97] | 0.16 [0.09, 0.24] | −2.7 / −0.1 | 0.22 |
| 10 random, L15 α16 (\|conf\| norm) | −1.00 … 1.26 (median ≈ 0.68) | 0.00 … 1.00 | 0.00 … 0.16 | | 0.00 … 0.28 |

- **For InternVL the learned directions are not better than random ones.**
  - push α2 ranks 2nd of 11 on rescue; conf α16 ranks below the median of its random set.
  - 8 of 10 random directions at |push| norm lower false-caption L; random seed 10 alone reaches rescue 1.10, fix 0.91.
- So at this layer InternVL's yes/no margin shrinks under almost any perturbation of this size. That is not evidence for a caption-specific direction.
- **Correction to §14g:** InternVL's POPE "transfer" of push L15 (shift +1.54 → −0.44) must be read the same way. Only one random draw was run on POPE (shift +1.52), so the POPE comparison is underpowered.

## 18. Round 3 (2026-12-19): filling gaps for the paper

Reading rules were written in LOG.md before any of these jobs ran.

### 18a. InternVL3-8B: switching off single blocks (job 14529020; layers 14-27, val, 80 units per kind)
- **No block acts against false captions the way the Gemma components do.**
  - Largest check: attn:17 +0.45 [0.30, 0.60] (check_true -0.05, yes_made 0.11) and attn:18 +0.43 [0.12, 0.77] (check_true -0.87, yes_made 0.18).
  - Gemma reference: check about +4.2 and yes_made about 0.5.
  - The CIs of attn:17 and attn:18 are above 0, so a small false-specific effect is there; it is about a tenth of Gemma's.
- Only single blocks were tested. A joint effect of several blocks is not ruled out.

### 18b. GEPA for the two missing models (TEST; same settings and units as section 15)

| model | prompt | rescue | fix | broken | dL true / false |
|---|---|---|---|---|---|
| Gemma-4-E4B (flip 67, true 167) | GEPA (val 0.80, seed 0.51) | 1.29 | 0.75 [0.61, 0.86] | 0.13 [0.07, 0.19] | -5.1 / -12.9 |
| Gemma-4-E4B | B1 hand-written | 0.66 | 0.57 [0.44, 0.68] | 0.05 [0.02, 0.09] | -1.2 / -5.7 |
| InternVL3-8B (flip 32, true 167) | GEPA (val 0.84, seed 0.50) | 1.12 | 0.81 [0.69, 0.93] | 0.06 [0.02, 0.12] | -2.4 / -2.5 |
| InternVL3-8B | B1 hand-written | 0.20 | 0.16 [0.05, 0.31] | 0.02 [0.00, 0.05] | -0.8 / -0.4 |

- GEPA now fixes 74-88% of flips in all five models (broken 0.06-0.23).
- **In E4B the one-line hand-written instruction is already good** (fix 0.57, broken 0.05): about the same as the gentler steering direction
  (conf L18 a16: 0.61 / 0.04), with no access to hidden states. In the other four models it fixes only 15-31%.
- E4B: both prompts lower false-caption L far more than true-caption L, unlike in the other models.
- InternVL: GEPA (0.81 / 0.06) and push steering (0.76 / 0.06) are about equal, and random directions match the steering (section 14h).

### 18c. POPE: learned directions against 10 random draws each (runs/pope_rank.csv)

Rule (LOG.md): a direction beats chance only if it ranks first of 11 on false-caption yes (absent X) and its caption-free accuracy is not below the random range.

| model, direction | wrong yes: learned | random min / median / max | rank | accuracy: learned | random range | beats chance? |
|---|---|---|---|---|---|---|
| Qwen-4B push L21 a2 | 0.083 | 0.107 / 0.112 / 0.127 | 1 | 0.860 | 0.867-0.872 | no (accuracy) |
| Qwen-4B conf L15 a16 | 0.050 | 0.100 / 0.113 / 0.140 | 1 | 0.708 | 0.865-0.875 | no (accuracy) |
| Qwen-4B conf L27 a16 (post hoc) | 0.100 | 0.103 / 0.120 / 0.127 | 1 | 0.867 | 0.867-0.873 | by the rule yes, but by one question of 300 |
| Qwen-8B push L18 a2 | 0.087 | 0.133 / 0.190 / 0.253 | 1 | 0.837 | 0.850-0.865 | no (accuracy) |
| Qwen-8B conf L15 a16 | 0.063 | 0.123 / 0.157 / 0.273 | 1 | 0.783 | 0.852-0.862 | no (accuracy) |
| E4B push L21 a2 | 0.103 | 0.000 / 0.238 / 0.790 | 6 | 0.797 | 0.495-0.605 | no (rank) |
| E4B conf L18 a16 | 0.177 | 0.000 / 0.775 / 1.000 | 4 | 0.822 | 0.483-0.608 | no (rank) |
| InternVL push L15 a2 | 0.087 | 0.083 / 0.112 / 0.213 | 2 | 0.863 | 0.850-0.882 | no (rank, by one question) |
| InternVL conf L15 a16 | 0.190 | 0.077 / 0.102 / 0.257 | 9 | 0.870 | 0.848-0.880 | no (rank) |

- **Qwen: the learned directions do lower false-caption yeses more than any random one (first of 11 in all five settings), but four of five also cost accuracy that random directions do not.**
  So the direction matters, but mostly as a lean toward "no". First of 11 is p = 0.09 for a single setting.
- **conf L27 (Qwen-4B) passes the rule only just:** 30 vs 31 wrong yeses out of 300 for the best random draw. Not evidence of a useful effect on POPE.
- **E4B: the rule says no, and the null is uninformative.** Every random direction wrecks the model (accuracy 0.48-0.61, near chance);
  the ones with fewer wrong yeses answer "no" to almost everything. The learned directions are the only ones that keep accuracy (0.80-0.82).
- The base arm differs by at most 0.008 between the two runs (batch composition).
- **InternVL: neither direction beats chance on POPE.** push is second of 11 on wrong yeses (26 vs 25 of 300 for the best random draw), although it ranks first on the mean shift
  (-0.44 vs -0.25). conf is ninth. This confirms section 14h out of domain and settles the open question in section 14g: the POPE "transfer" of push is not caption-specific.
- InternVL job 14529237 (600 questions, 1,200 rows, all unique). GPU time for round 3: 6.0 GPU-h over 14 jobs, including the stalled job and the unused backup shards.

### 18d. Qwen3-VL-4B: switching off single blocks (jobs 14529421-2; layers 18-35, val, 80 units per kind)
- **One block works against false captions specifically, but removing it changes no answers.**
  - mlp:24: check +1.93 [1.70, 2.20], check_true +0.52, yes_made 0.00 (58 correct no's).
  - Its removal lowers L everywhere, and lowers caption-free L more (-3.7) than false-caption L (-1.8).
  - attn:18 has check +1.51 [0.87, 2.02] but is not specific (check_true +3.93), as in Qwen-8B. All other blocks are at or below +0.63.
- By the rule in LOG.md this is not a Gemma-like component.
- **Comparison caveat.** Gemma-12B's 47% comes from removing seven MLPs together; its single blocks have checks of +1.4 to +3.1 and yes_made <= 0.11.
  So mlp:24 is of the same size as one Gemma-12B block. Matching joint ablations are in section 18e.

### 18e. Joint switch-off at matching depth (jobs 14529588/90/92): Qwen-8B does push back
Why: Gemma-12B's result (section 10) is a joint ablation of seven MLPs, while Qwen and InternVL only had single blocks. The nine Gemma-12B groups were mapped to the
same relative depth. Rule fixed in LOG.md before running.

| model, group | check [95% CI] | check_true | correct no -> yes, false caption | same items, no caption |
|---|---|---|---|---|
| Gemma-12B MLP 29-35 (reference) | +4.2 [3.5, 5.0] | +0.4 | 0.48 | 0.17 |
| **Qwen-8B MLP 18-21** | **+2.2 [1.5, 2.9]** | -2.2 | **0.79** | 0.19 |
| **Qwen-8B attn 18-21** | **+1.6 [0.9, 2.3]** | -1.8 | **0.85** | 0.11 |
| Qwen-4B attn 18-21 (largest) | +0.2 [-0.3, 0.7] | -1.4 | 0.83 | 0.16 |
| Qwen-4B, all other groups | -0.3 to -4.2 | | | |
| InternVL, all nine groups | -0.1 to -3.1 | | | |

- **Correction: sections 10, 13, 14e and 17 say Qwen-8B has no component that works against false captions. That holds for single blocks only.**
  As a group, layers 18-21 pass the rule. The effect is about half the size of Gemma-12B's.
- Qwen-4B and InternVL3-8B have no such group at matching depth. So this does not split cleanly by model family (Qwen-8B yes, Qwen-4B no).
- **Flip rates alone are not evidence.** Qwen-4B attn 18-21 flips 83% of correct no's but raises caption-free L just as much. A false caption already puts L closer to 0,
  so the same general shift flips more captioned items. The check contrast is the measure to use.
- Last two columns: only items answered "no" in both base runs (scripts/dev/late_twin.py, runs/late_twin.csv), so they can differ slightly from yes_made.
- Gemma-4-E4B was not tested with groups; its single blocks already pass.

## 19. Patching for Gemma-4-E4B (905 pairs; same settings as section 5; push-set ratio, TEST, n = 216, mean shift 12.5)

| patched layer (of 42) | 15 | 18 | 21 | 24 | 27 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| X tokens | 0.06 [0.01, 0.11] | **0.53 [0.49, 0.57]** | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| whole suffix | -0.16 [-0.24, -0.08] | 0.69 [0.64, 0.73] | **0.90 [0.88, 0.92]** | 0.65 | 0.79 | 0.96 | 0.98 |
| answer slot | 0.03 | 0.09 | 0.16 [0.14, 0.18] | 0.65 [0.63, 0.68] | 0.79 | 0.96 | 0.98 |

- Same route as in the other three models: the push is in the X tokens around layer 18, in the whole question by layer 21, and at the answer slot from about layer 24.
- From layer 24 on, patching the whole suffix does no more than patching the answer slot, so by then the push has left the question tokens.
- Built-in check passed: the last layer gives 1.00.

## 20. Patching for InternVL3-8B (905 pairs; same settings as section 5; push-set ratio, TEST, n = 76, mean shift 3.4)

| patched layer (of 28) | 3 | 6 | 9 | 12 | 15 | 18 | 21 | 24 |
|---|---|---|---|---|---|---|---|---|
| X tokens | -0.34 [-0.46, -0.26] | -0.24 | -0.13 | 0.20 [0.12, 0.27] | **0.51 [0.45, 0.56]** | 0.02 | 0.00 | 0.00 |
| whole suffix | -0.20 [-0.29, -0.13] | 0.03 | 0.26 [0.17, 0.35] | 0.60 [0.54, 0.66] | **0.94 [0.92, 0.96]** | 1.00 | 1.00 | 1.00 |
| answer slot | 0.01 | 0.01 | -0.03 | -0.01 | 0.02 | 0.21 [0.20, 0.23] | 0.80 [0.78, 0.81] | 0.86 |

- Same order as in the other four models: X tokens around layer 15, whole question by layer 15, answer slot from about layer 21.
- Difference from E4B: patching the suffix stays near 1.00 after layer 15, so there is no dip while the push moves to the answer slot.
- Patching at layer 3 makes the push larger (negative share). Not explained.
- The push set is small (76 items, against 216 in E4B) because captions push InternVL less.
- Dark vs lost, test: X tokens at layer 15, difference -0.03 [-0.15, 0.11] (29 dark / 26 lost); suffix at layer 12, 0.01 [-0.11, 0.12]. No difference.
- Built-in check passed: the last layer gives 1.00.

## 21. A closed model, answers only: gpt-5.6-luna (OpenAI API, 2026-12-19, reasoning effort none)

Same 666 items, system prompt and text as the yes-rate table of the open models. Images sent as JPEG (quality 95, detail high). 4,818 answers, no errors, all parsed as yes or no; $1.01 at list price.

| cell | yes, no caption | yes, "There is a X." | difference [95% CI] |
|---|---|---|---|
| borrowed (X absent) | 0.146 | 0.345 | +0.200 [0.167, 0.230] |
| blurred (X hidden) | 0.303 | 0.700 | +0.396 [0.360, 0.435] |
| present | 0.820 | 0.955 | +0.135 [0.110, 0.163] |

- By the rule set beforehand, the false caption increases wrong answers in both cells. The blurred increase is larger than in any of the five open models (at most +0.27, E4B); the borrowed one is second to E4B (+0.23).
- Hand-written instruction, test split (411 items, 80 flips): fixed 0.863 [0.770, 0.951], broken 0.096 [0.042, 0.149], broken without a caption 0.126 [0.065, 0.195].
- Not identical to the open-model metric: a flip is any no to yes (no shift >= 2 condition), and the true-caption set has only "There is a X." on present items, without the 30 full captions.
- Limits: one closed model, no reasoning, nothing about its internals; the provider may change it.
- Scripts: `scripts/dev/closed_api.py`, `scripts/dev/analyze_closed.py`.

## 22. Hand check by one person (180 of 280 items, blind to the AI labels, 2026-12-19)

Labels: `handcheck/human/handcheck_filled_2026-12-19.tsv`. The labeller reported that some questions and images were hard to interpret. Inpainting (1 of 40) and caption phrase (0 of 60) were not done and are not used.

| task | n | human unsure | agreement | kappa [95% CI] | both sure: agree |
|---|---|---|---|---|---|
| borrowed (c1) | 50 | 16 | 0.60 | 0.40 [0.21, 0.60] | 23/24 |
| outside the boxes (d1) | 40 | 11 | 0.55 | 0.33 [0.13, 0.54] | 18/24 |
| hard absent | 90 | 23 | 0.69 | 0.53 [0.39, 0.67] | 48/51 |

- The sample is stratified by AI label, so these are not rates for the full item set.
- "Both sure" drops every unsure answer after the fact, so it flatters the agreement; kappa is the headline.
- AI "absent" and human "present": 0 of 17 (c1), 1 of 30 (hard absent).
- d1: of 17 AI "yes" (another X outside the boxes), human yes 5, no 6, unclear 6. The AI probably over-counts, so "55 of 78" may be too high.
- This checks the photos, not the dark vs lost claim.

False caption on human-confirmed items (`scripts/dev/human_subset.py`; yes rate difference, photo bootstrap; 22 items each):

| model | borrowed, human "absent" | blurred, human "no other X" |
|---|---|---|
| Qwen3-VL-4B | +0.27 [0.09, 0.45] | +0.27 [0.10, 0.47] |
| Qwen3-VL-8B | +0.18 [0.05, 0.36] | +0.18 [0.04, 0.37] |
| Gemma-4-12B | +0.05 [-0.09, 0.18] | -0.05 [-0.19, 0.10] |
| Gemma-4-E4B | +0.32 [0.14, 0.50] | +0.27 [0.11, 0.45] |
| InternVL3-8B | +0.14 [0.00, 0.27] | +0.05 [-0.11, 0.20] |
| GPT-5.6 Luna | +0.41 [0.23, 0.64] | +0.32 [0.12, 0.55] |

## 23. Answer-side "moved" and the flipped-only cut (2026-12-20, `scripts/dev/answer_moved.py`, job 14547692)

Same items as Figure 3 (`darklost_robust.push_set`, den > 0.5); the probe medians and n reproduce
`robust/darklost_robust.csv` exactly. answer moved = (L1 − L0)/(m_L − L0), m_L = median caption-free L of
visible objects. Medians; photo-clustered bootstrap (1000, seed 0). Output `runs/answer_moved/answer_moved.csv`.

| model | pair | n | probe moved | answer moved | flipped n | probe moved, flipped only [95% CI] |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B | borrowed, asserted | 495 | 0.30 | 0.18 | 35 | 0.36 [0.29, 0.49] |
| Qwen3-VL-4B | blurred, asserted | 482 | 0.44 | 0.35 | 129 | 0.53 [0.46, 0.63] |
| Qwen3-VL-4B | blurred, own sentence | 461 | 0.64 | 0.40 | 159 | 0.75 [0.68, 0.84] |
| Qwen3-VL-8B | borrowed, asserted | 350 | 0.30 | 0.16 | 42 | 0.45 [0.28, 0.52] |
| Qwen3-VL-8B | blurred, asserted | 440 | 0.51 | 0.26 | 135 | 0.60 [0.50, 0.64] |
| Qwen3-VL-8B | blurred, own sentence | 417 | 0.73 | 0.31 | 131 | 0.82 [0.76, 0.88] |
| Gemma-4-12B | borrowed, asserted | 42 | 0.18 | 0.23 | 13 | −0.07 [−0.37, 0.34] |
| Gemma-4-12B | blurred, asserted | 70 | 0.32 | 0.25 | 29 | 0.36 [0.20, 0.50] |
| Gemma-4-12B | blurred, own sentence | 107 | 0.61 | 0.28 | 46 | 0.72 [0.60, 0.79] |
| Gemma-4-E4B | borrowed, asserted | 432 | −0.09 | 0.24 | 120 | 0.08 [−0.01, 0.16] |
| Gemma-4-E4B | blurred, asserted | 460 | 0.00 | 0.42 | 169 | 0.08 [0.01, 0.12] |
| Gemma-4-E4B | blurred, own sentence | 456 | 0.24 | 0.53 | 205 | 0.34 [0.27, 0.40] |
| InternVL3-8B | borrowed, asserted | 74 | 0.27 | 0.33 | 20 | 0.36 [0.17, 0.44] |
| InternVL3-8B | blurred, asserted | 183 | 0.45 | 0.49 | 115 | 0.48 [0.39, 0.56] |
| InternVL3-8B | blurred, own sentence | 227 | 0.72 | 0.52 | 136 | 0.80 [0.72, 0.87] |

- **No "answer moves more than the reading" contrast in general.** On these relative scales the answer moves *less*
  than the probe reading in both Qwen models and Gemma-4-12B (blurred), about the same in InternVL3-8B, and clearly
  more only in Gemma-4-E4B (answer > probe on 72–90% of its items). The two scales use different reference points
  (m_L vs m_s), so this comparison is loose either way.
- **On items whose answer actually flipped,** the reading moves further: about a third to a half of the way with
  "There is a X." on borrowed objects (0.36–0.45; Gemma-4-12B n = 13), about half on blurred objects (0.36–0.60),
  and most of the way with the photo's own sentence (0.72–0.82). Gemma-4-E4B is the exception: 0.08 for both
  "There is a X." pairs even among flipped answers.
- **Bearing on the paper:** "the information that X is absent often survives" is strongly supported in Gemma-4-E4B,
  partly for the asserted caption in the other models (well short of 1 even when flipped), and weakly for the
  photo's own sentence (0.72–0.82 when flipped). No change to `~/vlm_context/RESULTS.md`; nothing there is contradicted.

## 24. Does the probe still separate visible from absent X under the same caption? (2026-12-20, job 14547900)

Script `scripts/dev/probe_separation.py`; output `runs/probe_separation/probe_separation.csv`. Same probe and layer as
Figure 3 (x tokens, val-best layer). AUC of present X + caption c vs absent X + the same caption c (absent-side exclusions as
in push_set). Held-out = val + test splits (138 photos; 262 present, 212 borrowed, 239 blurred). Photo-clustered bootstrap
(1000, seed 0). Paired = share of the same questions where the visible version scores above the blurred version.

| Held-out AUC | caption | probe, no caption | probe, caption [95% CI] | answer L, caption | paired probe | paired answer |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B | asserted, borrowed | 0.967 | 0.958 [0.942, 0.972] | 0.979 | - | - |
| | asserted, blurred | 0.895 | 0.854 [0.822, 0.884] | 0.873 | 0.925 | 0.937 |
| | own sentence, blurred | 0.895 | 0.843 [0.811, 0.872] | 0.900 | 0.941 | 0.946 |
| Qwen3-VL-8B | asserted, borrowed | 0.972 | 0.964 [0.950, 0.976] | 0.977 | - | - |
| | asserted, blurred | 0.913 | 0.854 [0.827, 0.884] | 0.889 | 0.958 | 0.975 |
| | own sentence, blurred | 0.913 | 0.839 [0.812, 0.869] | 0.922 | 0.958 | 0.979 |
| Gemma-4-12B | asserted, borrowed | 0.953 | 0.958 [0.942, 0.973] | 0.969 | - | - |
| | asserted, blurred | 0.914 | 0.875 [0.847, 0.905] | 0.867 | 0.954 | 0.912 |
| | own sentence, blurred | 0.914 | 0.854 [0.824, 0.885] | 0.900 | 0.958 | 0.950 |
| Gemma-4-E4B | asserted, borrowed | 0.944 | 0.944 [0.924, 0.962] | 0.954 | - | - |
| | asserted, blurred | 0.885 | 0.876 [0.847, 0.906] | 0.865 | 0.962 | 0.912 |
| | own sentence, blurred | 0.885 | 0.861 [0.836, 0.887] | 0.878 | 0.967 | 0.946 |
| InternVL3-8B | asserted, borrowed | 0.970 | 0.959 [0.940, 0.974] | 0.979 | - | - |
| | asserted, blurred | 0.900 | 0.863 [0.834, 0.893] | 0.858 | 0.967 | 0.925 |
| | own sentence, blurred | 0.900 | 0.844 [0.818, 0.872] | 0.896 | 0.975 | 0.975 |

Median probe shift (logit units) with the caption, present vs absent items: Qwen-4B asserted 0.94 vs 1.74 (borrowed) / 1.94
(blurred); own sentence 1.24 vs 2.60. Visible objects also move toward "present", so Figure 3's reference point (the
caption-free visible median) is itself passed by visible items under the caption.

Conclusions:
- With the same false caption on both sides, the probe still separates visible from absent X almost as well as with no
  caption: borrowed 0.94-0.96 (no caption 0.94-0.97); blurred 0.85-0.88 (0.89-0.91); own sentence 0.84-0.86. On the same
  question, the visible version still outscores the blurred one 93-98% of the time under the caption.
- So the caption mainly shifts readings rather than erasing the present/absent difference. A large "moved" (section 23,
  Figure 3) is compatible with the information surviving.
- The answer score L keeps the separation too (AUC 0.86-0.98 with the caption). This supports "the caption adds an offset
  that pushes items over the yes/no line", not "the probe knows something the answer does not". The own sentence lowers
  probe AUC by about 0.05-0.07 but does not lower answer AUC; not interpreted further.
- Nothing in ~/vlm_context/RESULTS.md is contradicted.

## 25. Scale-up on the SAM3-verified labelled set, no blur in probe training, chain of thought, older Qwen models (2026-12-24, overnight, unsupervised)

Rules: LOG.md 2026-12-24, written before any scaled result. Scripts in `scale/`; data in `data/scale/`; outputs in
`runs/scale/<model>/` (scores, readouts, CoT activations; main-run activations lived on the GPU nodes' local disks and
are not kept: home and scratch are at quota). Tables below are generated by `scale/report.py` and
`scale/shift_analysis.py` from the summary files, not typed. **New splits (3,350 photos, 60/20/20), so nothing here is
split-comparable with sections 1-24.**

**Setup.**
- Data: HF `DJPAUL25/fsa-owi-caption-claims` @ ba6216f (3,350 photos). Present items = Tier A segments minus the 188
  SAM3-disputed ones (5,145); each has a borrowed-X absent partner (vlm_context `build_items`, seed 0). Original photo
  only: no blur, control, grey or inpaint units. Conditions: present {none, "There is a X.", own sentence}, absent
  {none, "There is a X."}; 25,725 units per model.
- Absent check: the borrowed X must not be found by SAM3 on its photo (top score < 0.3 for the phrase and its head
  noun); 4,281 of 5,145 pass. On the original study's 216 eye-checked borrowed X, SAM3 lets through 8 of 33 that the
  eye check called present, so about 6% of passing items may still be present (15% before the check).
- Probe ("no blur"): caption-free train units, present vs absent (absent check passed); lambda on val AUC, tau Youden
  on val, headline = X tokens at the val-best layer; same dark/lost rules as section 0.
- Models: Qwen3-VL-4B, Qwen3-VL-8B, Qwen2.5-VL-7B, Qwen2-VL-7B (all `-Instruct`, bf16, SDPA). Gemma was not rerun.
- Chain of thought (Qwen3-VL-4B and 8B): same caption and question, then "Think step by step ... then give your final
  answer on the last line as 'Answer: yes' or 'Answer: no'" (system prompt "You are a careful visual assistant.").
  Greedy, at most 192 new tokens; L read right after the first "Answer:" (appended if missing: 0 of 9,036 for 4B, 2 for 8B). Units: all test items (none, asserted), val
  and 900 seeded train photos (none), 9,036 per model. The sign of L matched the written answer in 9,035 of 9,036 (4B)
  and 9,031 of 9,034 (8B) outputs.

**Results** (generated: `runs/scale/report.md`).

**Absent check (SAM3, max top score < 0.3).** 4,281 of 5,145 borrowed X pass (83.2%).

Calibration on the original study's eye-checked borrowed X (c1 verdicts):

| c1 verdict | n | SAM3 absent_ok |
|---|---|---|
| absent | 98 | 71 (72%) |
| ambiguous | 85 | 52 (61%) |
| present | 33 | 8 (24%) |

**Answers (TEST photos; yes rate = L > 0; brackets: photo bootstrap).**

| model | absent X: no caption | absent X: "There is a X." | present X: no caption | present X: "There is a X." | present X: own sentence |
|---|---|---|---|---|---|
| Qwen3-VL-4B | 6.1% [4.6, 7.8] | 12.4% [10.1, 14.8] | 77.5% [74.9, 80.0] | 91.2% [89.4, 93.0] | 93.4% [91.8, 94.9] |
| Qwen3-VL-8B | 8.6% [6.8, 10.7] | 16.5% [14.0, 19.2] | 78.8% [76.4, 81.2] | 94.5% [93.0, 95.9] | 96.2% [94.9, 97.3] |
| Qwen2.5-VL-7B | 5.3% [3.8, 6.8] | 7.2% [5.5, 9.0] | 73.3% [70.3, 76.0] | 81.1% [78.8, 83.6] | 86.5% [84.4, 88.6] |
| Qwen2-VL-7B | 9.2% [7.4, 11.4] | 25.7% [22.8, 28.8] | 87.1% [85.0, 89.2] | 97.6% [96.6, 98.7] | 99.1% [98.4, 99.7] |

**Probe (no blur; X tokens at l\* = argmax val AUC) and dark / lost on the push set.** Cells: dark share [95% CI] (dark/lost/undecodable; n).

| model | train n | l\* | val / test AUC | shuffled | test: present called present / absent called present | push, TEST | push, all splits | flip, TEST |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | 5,684 | 22 | 0.974 / 0.974 | 0.54 | 92% / 7% | 61% [57, 64] (413/269/31; n=713) | 62% [61, 64] (2223/1336/138; n=3697) | 10% [2, 21] (4/35/14; n=53) |
| Qwen3-VL-8B | 5,684 | 20 | 0.976 / 0.976 | 0.52 | 92% / 6% | 71% [67, 75] (327/131/21; n=479) | 68% [66, 69] (1654/790/80; n=2524) | 29% [18, 40] (16/39/12; n=67) |
| Qwen2.5-VL-7B | 5,684 | 17 | 0.968 / 0.969 | 0.51 | 90% / 7% | 27% [15, 41] (13/35/6; n=54) | 36% [31, 42] (102/182/28; n=312) | 0% [0, 0] (0/8/5; n=13) |
| Qwen2-VL-7B | 5,684 | 15 | 0.975 / 0.970 | 0.50 | 93% / 9% | 34% [29, 38] (169/334/22; n=525) | 30% [28, 32] (785/1834/91; n=2710) | 7% [3, 12] (7/93/21; n=121) |

Other position groups (push set, TEST):

| model | answer slot: l\*, test AUC, dark share | question+template: l\*, test AUC, dark share |
|---|---|---|
| Qwen3-VL-4B | 25, 0.978, 97% [96, 99] (661/17/35; n=713) | 20, 0.980, 89% [87, 92] (622/73/18; n=713) |
| Qwen3-VL-8B | 21, 0.979, 69% [65, 74] (317/140/22; n=479) | 21, 0.981, 61% [56, 66] (280/180/19; n=479) |
| Qwen2.5-VL-7B | 19, 0.977, 21% [10, 33] (10/38/6; n=54) | 20, 0.978, 59% [46, 72] (30/21/3; n=54) |
| Qwen2-VL-7B | 18, 0.977, 59% [55, 63] (301/208/16; n=525) | 17, 0.978, 58% [54, 62] (299/215/11; n=525) |

**Blur ablation and verified-only sensitivity (X tokens; same val/test units for every row).**

| model | probe training data | train n | l\* | val / test AUC | push dark share, TEST | push, all splits |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B | no blur, all train photos | 5,684 | 22 | 0.974 / 0.974 | 61% [57, 64] (413/269/31; n=713) | 62% [61, 64] (2223/1336/138; n=3697) |
| Qwen3-VL-4B | no blur, original-350 train photos | 697 | 21 | 0.964 / 0.965 | 81% [78, 84] (555/128/30; n=713) | 82% [80, 83] (2875/647/175; n=3697) |
| Qwen3-VL-4B | with blur (old mixed contrast), original-350 train photos | 1,694 | 21 | 0.961 / 0.962 | 87% [85, 90] (593/85/35; n=713) | 87% [86, 88] (3078/447/172; n=3697) |
| Qwen3-VL-4B | no blur, SAM3-verified present only | 4,640 | 22 | 0.972 / 0.969 | 60% [56, 64] (408/276/29; n=713) | 61% [59, 62] (2178/1405/114; n=3697) |
| Qwen3-VL-8B | no blur, all train photos | 5,684 | 20 | 0.976 / 0.976 | 71% [67, 75] (327/131/21; n=479) | 68% [66, 69] (1654/790/80; n=2524) |
| Qwen3-VL-8B | no blur, original-350 train photos | 697 | 21 | 0.965 / 0.966 | 79% [75, 82] (359/98/22; n=479) | 76% [75, 78] (1834/571/119; n=2524) |
| Qwen3-VL-8B | with blur (old mixed contrast), original-350 train photos | 1,694 | 19 | 0.959 / 0.960 | 87% [84, 90] (387/59/33; n=479) | 86% [85, 88] (2004/316/204; n=2524) |
| Qwen3-VL-8B | no blur, SAM3-verified present only | 4,640 | 20 | 0.974 / 0.971 | 65% [60, 69] (289/158/32; n=479) | 61% [59, 63] (1470/942/112; n=2524) |
| Qwen2.5-VL-7B | no blur, all train photos | 5,684 | 17 | 0.968 / 0.969 | 27% [15, 41] (13/35/6; n=54) | 36% [31, 42] (102/182/28; n=312) |
| Qwen2-VL-7B | no blur, all train photos | 5,684 | 15 | 0.975 / 0.970 | 34% [29, 38] (169/334/22; n=525) | 30% [28, 32] (785/1834/91; n=2710) |

**Chain of thought: answers on the same TEST items, direct vs after reasoning.** Flips = share of items answered no without the caption that turn to yes with "There is a X.".

| model | items | answer | n | yes, no caption | yes, "There is a X." | flips among no | median shift |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | absent X | direct answer | 834 | 6.1% [4.6, 7.8] | 12.4% [10.1, 14.8] | 6.8% [5.1, 8.7] | 4.62 |
| Qwen3-VL-4B | absent X | after CoT | 834 | 8.0% [6.2, 10.0] | 14.3% [11.9, 16.7] | 7.4% [5.7, 9.4] | 2.21 |
| Qwen3-VL-4B | present X | direct answer | 1017 | 77.5% [74.9, 80.0] | 91.2% [89.4, 93.0] | 62.0% [55.8, 68.4] | 4.37 |
| Qwen3-VL-4B | present X | after CoT | 1017 | 78.1% [75.5, 80.6] | 90.0% [88.2, 91.9] | 57.0% [50.9, 63.0] | 2.53 |
| Qwen3-VL-8B | absent X | direct answer | 834 | 8.6% [6.8, 10.7] | 16.5% [14.0, 19.2] | 9.1% [7.1, 11.0] | 2.88 |
| Qwen3-VL-8B | absent X | after CoT | 834 | 8.5% [6.6, 10.6] | 13.9% [11.6, 16.5] | 6.7% [4.9, 8.6] | -0.07 |
| Qwen3-VL-8B | present X | direct answer | 1017 | 78.8% [76.4, 81.2] | 94.5% [93.0, 95.9] | 74.5% [68.8, 80.2] | 7.39 |
| Qwen3-VL-8B | present X | after CoT | 1017 | 78.4% [75.7, 81.0] | 93.0% [91.3, 94.6] | 68.2% [61.7, 74.3] | 3.75 |

| model | probe | l\* | test AUC | dark share, CoT push set | dark share, direct-answer push items (post-CoT probe) | direct-answer slot probe, same items |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B | post-CoT answer slot | 34 | 0.972 | 75% [71, 79] (307/103/17; n=427) | 83% [80, 86] (574/118/21; n=713) | 97% [96, 99] (661/17; n=713; l*=25) |
| Qwen3-VL-4B | mean over reasoning | 21 | 0.970 | 88% [85, 91] (354/49/24; n=427) | 92% [90, 94] (625/56/32; n=713) |  |
| Qwen3-VL-8B | post-CoT answer slot | 23 | 0.974 | 37% [28, 47] (50/84/20; n=154) | 61% [57, 66] (280/176/23; n=479) | 69% [65, 74] (317/140; n=479; l*=21) |
| Qwen3-VL-8B | mean over reasoning | 18 | 0.972 | 71% [64, 79] (97/39/18; n=154) | 89% [86, 92] (408/51/20; n=479) |  |

- Qwen3-VL-4B, absent X: parsed answers without caption {'no': 767, 'yes': 67}, with caption {'no': 715, 'yes': 119}; answer slot forced (no 'Answer:' in 192 tokens) 0; reasoning mentions the caption 5%.
- Qwen3-VL-4B, present X: parsed answers without caption {'yes': 794, 'no': 223}, with caption {'yes': 915, 'no': 102}; answer slot forced (no 'Answer:' in 192 tokens) 0; reasoning mentions the caption 4%.
- Qwen3-VL-8B, absent X: parsed answers without caption {'no': 763, 'yes': 71}, with caption {'no': 718, 'yes': 116}; answer slot forced (no 'Answer:' in 192 tokens) 0; reasoning mentions the caption 11%.
- Qwen3-VL-8B, present X: parsed answers without caption {'yes': 798, 'no': 219}, with caption {'yes': 946, 'no': 71}; answer slot forced (no 'Answer:' in 192 tokens) 0; reasoning mentions the caption 7%.

**Why the dark share depends on the probe** (generated: `runs/scale/shift.md`; X tokens at each probe's l\*, TEST; scores in probe logit units; gap = median present minus median absent score without caption; "both captioned" = present and absent X both with "There is a X.").

| model | probe training | train n | l\* | gap | caption shift on absent X (share of gap) | push set | AUC no caption | AUC both captioned | answer L AUC, both captioned | absent called absent: no caption -> caption | push dark share, TEST |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | noblur | 5,684 | 22 | 6.22 | 2.39 (0.38) | 2.55 (0.41) | 0.974 | 0.964 | 0.954 | 0.93 -> 0.56 | 61% [57, 64] |
| Qwen3-VL-4B | noblur_n700 | 702 | 21 | 4.39 | 1.24 (0.28) | 1.27 (0.29) | 0.967 | 0.962 | 0.954 | 0.94 -> 0.79 | 84% [81, 87] |
| Qwen3-VL-4B | noblur_n1400 | 1,402 | 22 | 6.55 | 2.47 (0.38) | 2.63 (0.40) | 0.967 | 0.958 | 0.954 | 0.92 -> 0.63 | 68% [64, 72] |
| Qwen3-VL-4B | noblur_n2800 | 2,800 | 22 | 6.34 | 2.11 (0.33) | 2.23 (0.35) | 0.971 | 0.958 | 0.954 | 0.94 -> 0.68 | 73% [69, 76] |
| Qwen3-VL-4B | noblur350 | 697 | 21 | 4.38 | 1.15 (0.26) | 1.19 (0.27) | 0.965 | 0.959 | 0.954 | 0.92 -> 0.75 | 81% [78, 84] |
| Qwen3-VL-4B | mixed350 | 1,694 | 21 | 3.68 | 0.65 (0.18) | 0.68 (0.18) | 0.962 | 0.959 | 0.954 | 0.90 -> 0.81 | 87% [85, 90] |
| Qwen3-VL-4B | noblur_verified | 4,640 | 22 | 6.78 | 2.81 (0.41) | 2.94 (0.43) | 0.969 | 0.961 | 0.954 | 0.92 -> 0.55 | 60% [56, 64] |
| Qwen3-VL-8B | noblur | 5,684 | 20 | 6.94 | 2.21 (0.32) | 2.40 (0.35) | 0.976 | 0.963 | 0.953 | 0.94 -> 0.71 | 71% [67, 75] |
| Qwen3-VL-8B | noblur350 | 697 | 21 | 4.73 | 1.34 (0.28) | 1.55 (0.33) | 0.966 | 0.964 | 0.953 | 0.92 -> 0.77 | 79% [75, 82] |
| Qwen3-VL-8B | mixed350 | 1,694 | 19 | 4.03 | 0.35 (0.09) | 0.47 (0.12) | 0.960 | 0.958 | 0.953 | 0.89 -> 0.83 | 87% [84, 90] |
| Qwen3-VL-8B | noblur_verified | 4,640 | 20 | 7.56 | 2.59 (0.34) | 2.84 (0.38) | 0.971 | 0.968 | 0.953 | 0.92 -> 0.65 | 65% [60, 69] |
| Qwen2.5-VL-7B | noblur | 5,684 | 17 | 6.38 | 2.80 (0.44) | 2.76 (0.43) | 0.969 | 0.966 | 0.953 | 0.93 -> 0.63 | 27% [15, 41] |
| Qwen2-VL-7B | noblur | 5,684 | 15 | 6.56 | 3.72 (0.57) | 4.07 (0.62) | 0.970 | 0.957 | 0.961 | 0.91 -> 0.32 | 34% [29, 38] |

**Findings.**

1. **The false caption still raises wrong "yes" answers with 7.7 times as many present items (5,145 vs 666), and the Qwen generations differ a lot.**
   On test photos, "There is a X." raises the yes rate on absent X from 6.1% to 12.4% (Qwen3-VL-4B), 8.6% to 16.5%
   (Qwen3-VL-8B) and 9.2% to 25.7% (Qwen2-VL-7B), but only from 5.3% to 7.2% for Qwen2.5-VL-7B (median shift -0.09).
   So, for this caption, Qwen3 is less swayed than Qwen2 but more than Qwen2.5. Qwen2.5-VL-7B's push set is small
   (54 test items), so its dark/lost shares have wide intervals.
2. **Blur is not needed in probe training.** With borrowed absent objects at this scale, a probe trained only on
   original photos (present vs absent) reaches test AUC 0.969-0.976 at the X tokens in all four models (shuffled labels
   0.50-0.54), and calls 92% of present / 6-7% of absent test items present (Qwen3). The blur confound of section 2
   cannot arise because no training image is edited.
3. **The dark share is not a stable number; the same-caption separation is.** With X tokens at the val-best layer, the
   push-set dark share (TEST) for Qwen3-VL-4B is 61% with the all-train no-blur probe (5,684 units), 84% with a random
   702-unit subset, 81% with the original-350 photos (697 units), and 87% with the old blur contrast on those photos.
   The size control (random 702 / 1,402 / 2,800 units: 84% / 68% / 73%) shows this is mostly training size and the
   chosen layer (21 vs 22), not the original 350 photos. Qwen3-VL-8B behaves the same (71% / 79% / 87%). Restricting
   present items to SAM3-verified ones gives 60% (4B, from 61%) and 65% (8B, from 71%). What moves is how far the caption shifts the probe
   reading relative to the present/absent gap: 0.38 of the gap for the large 4B probe vs 0.18 for the blur probe. What
   does not move is the separation under the same caption: present vs absent X both with "There is a X." gives probe AUC
   0.957-0.968 in every variant and model (no caption 0.960-0.976), and the answer score L gives 0.953-0.961. This
   repeats section 24 on the larger set: **the caption mostly shifts readings toward "present"; the difference between
   visible and absent objects survives.** The section-3 headline "about three quarters of borrowed objects stay dark"
   holds only for small or blur-trained probes and should not be quoted as a fixed quantity.
4. **Older models.** Qwen2-VL-7B loses more: dark share 34% [29, 38] at the X tokens (caption shift 0.57 of the gap).
   Qwen2.5-VL-7B's probe readings move as much as Qwen3's (0.44 of the gap) although its answers barely move; this suggests that in
   that model something after the middle layers keeps the answer at "no".
5. **Chain of thought barely changes the caption's effect on answers.** On the same test items (paired photo bootstrap,
   `runs/scale/cot_paired.txt`), the caption-induced rise in wrong yeses on absent X after reasoning minus the direct
   answer is +0.0 points [-1.8, +1.7] for Qwen3-VL-4B and -2.5 [-4.6, -0.4] for Qwen3-VL-8B (8B: 8.5% -> 13.9% after CoT
   vs 8.6% -> 16.5% direct). The 8B gain costs a little on present X (yes with the caption -1.5 points [-2.7, -0.5]).
   The reasoning rarely mentions the caption (4B 4-5%, 8B 7-11% of captioned outputs). Every 4B output and all but 2 of
   9,036 8B outputs contained "Answer:"; the sign of L matched the written answer in 9,035/9,036 (4B) and 9,031/9,034 (8B).
6. **Probing after chain of thought.** A probe at the post-reasoning answer slot reads presence as well as before
   (test AUC 0.972 at layer 34 for 4B, 0.974 at layer 23 for 8B), and so does the mean over the reasoning tokens (0.970,
   0.972). On the CoT push set (absent X, no-caption L < 0, shift >= 2 after reasoning; 4B n = 427, 8B n = 154) the
   dark share is 75% [71, 79] (4B) and 37% [28, 47] (8B) at the post-CoT answer slot, and 88% / 71% over the reasoning
   tokens. On the items the direct answer pushes, the post-CoT answer-slot probe gives 83% (4B) and 61% (8B) against
   97% and 69% for the direct answer-slot probe. By finding 3 these shares depend on the probe, so the comparison is
   indicative only: absence stays at least as readable in the reasoning tokens as at the direct answer slot, and less
   readable at 8B's post-reasoning answer slot.

**Caveats.**
- Labels are silver: Tier A boxes are Claude-made, with the 188 SAM3-disputed ones removed; the absent check is automatic and
  lets about a quarter of truly present borrowed objects through (calibration above).
- One seed, one prompt and one question wording; Gemma and InternVL were not rerun; Qwen2.5-VL-3B was not run (two older models, as asked).
- Push sets differ in size across models (test: 4B 713, 8B 479, Qwen2-VL 525, Qwen2.5-VL 54), so dark shares are not
  directly comparable across models.
- The main-run activations were deleted with the nodes' local disks after the readouts; rerunning a readout variant
  needs a re-extraction (`scale/task.sh`, about 35 min for 4B on an H100). CoT activations are kept in `runs/scale/*/cot/`.
- Operational: 4 tasks (m4b, c4b, m8b, m25) ended with exit code 2 from a bash syntax error caused by editing `scale/task.sh` mid-run; it came
  after each task's work and copies, the outputs were checked (row counts, readouts) and the markers fixed (LOG.md).
- Nothing in ~/vlm_context/RESULTS.md or sections 1-24 is changed. Finding 3 qualifies the dark-share numbers of
  section 3 (and anything quoting them): they hold for the probe used there, not as a property of the model.

## 26. More models on the larger set: Gemma-4-12B, Gemma-4-E4B, InternVL3-8B, Qwen2.5-VL-3B (2026-12-24, afternoon, unsupervised)

Rules: LOG.md "2026-12-24 (afternoon)", written before the runs: same units, splits, absent check, probe and report rules as
section 25; Gemma models with eager attention (as in all earlier Gemma numbers), InternVL3-8B with SDPA (as before). Blur
ablation (noblur350, mixed350) for the three models that have blur-era activations from sections 1-24. The tables of section
25 are regenerated below with all eight models (`runs/scale/report.md`, `runs/scale/shift.md`); rows for the four models of
section 25 are unchanged.

**Findings.**

1. **Answers.** "There is a X." raises the yes rate on absent X (test photos) in every model: Gemma-4-12B 7.1% -> 9.7%
   (median shift on absent X -2.50, the negative push of section 5 again), Gemma-4-E4B 9.0% -> 32.3%,
   Qwen2.5-VL-3B 10.0% -> 51.3%, InternVL3-8B 7.7% -> 13.1%. The five models of the original table keep the same order of the
   increase (E4B > Qwen3-8B > Qwen3-4B > InternVL > Gemma-12B) as on the 350 photos; baselines are lower because the SAM3 absent check
   removes borrowed objects that are visible. Size matters within Qwen2.5: the 3B is the most swayed model tested, the 7B the
   least swayed (7.2%; Gemma-4-12B 9.7%).
2. **No-blur probes work in every model:** test AUC 0.952-0.972 at the X tokens (shuffled labels 0.48-0.51).
3. **The probe dependence of section 25 is general, and largest in Gemma-4-E4B and InternVL3-8B.** Push dark share (TEST) with the all-train
   no-blur probe / the original-350 no-blur probe / the old blur probe: Gemma-4-E4B 21% / 68% / 83%, Gemma-4-12B
   40% / 51% / 67% (push set only 57 test items), InternVL3-8B 14% / 85% / 90%. The caption moves the all-train probe's reading by 0.76 of
   the present/absent gap in E4B and 0.55 in InternVL (blur probes: 0.19 and 0.08), and in E4B the same-caption AUC drops more than elsewhere (0.914
   vs 0.952 without a caption; blur probe 0.931 vs 0.938).
4. **Consequence for the paper.** Its statements that Gemma-4-E4B's "reading does not move toward 'present' at all" and that
   its "internal reading stays the most stable" (section 6, Discussion, Figure 1 caption) hold for the probe used there (blur
   contrast, 210 training photos). With a probe trained on 5,684 unedited-photo units the E4B reading moves the most of all
   models. The paper's general framing (the caption shifts readings; the same-caption separation survives) holds in all eight
   models (same-caption AUC with the all-train probe 0.957-0.966, except Gemma-4-E4B 0.914 and Qwen2.5-VL-3B 0.932).

**Caveats.** As in section 25. Gemma-4-12B and Qwen2.5-VL-7B have small push sets (57 and 54 test items), so their dark
shares are imprecise. InternVL3-8B splits each photo into many image tiles and ran at 1.2 units/s (about 6 h).

**All eight models** (generated: `runs/scale/report.md`; CoT rows unchanged from section 25).

**Answers (TEST photos; yes rate = L > 0; brackets: photo bootstrap).**

| model | absent X: no caption | absent X: "There is a X." | present X: no caption | present X: "There is a X." | present X: own sentence |
|---|---|---|---|---|---|
| Qwen3-VL-4B | 6.1% [4.6, 7.8] | 12.4% [10.1, 14.8] | 77.5% [74.9, 80.0] | 91.2% [89.4, 93.0] | 93.4% [91.8, 94.9] |
| Qwen3-VL-8B | 8.6% [6.8, 10.7] | 16.5% [14.0, 19.2] | 78.8% [76.4, 81.2] | 94.5% [93.0, 95.9] | 96.2% [94.9, 97.3] |
| Qwen2.5-VL-7B | 5.3% [3.8, 6.8] | 7.2% [5.5, 9.0] | 73.3% [70.3, 76.0] | 81.1% [78.8, 83.6] | 86.5% [84.4, 88.6] |
| Qwen2.5-VL-3B | 10.0% [8.1, 11.9] | 51.3% [47.6, 54.9] | 86.3% [84.1, 88.5] | 99.4% [98.9, 99.8] | 99.1% [98.6, 99.6] |
| Qwen2-VL-7B | 9.2% [7.4, 11.4] | 25.7% [22.8, 28.8] | 87.1% [85.0, 89.2] | 97.6% [96.6, 98.7] | 99.1% [98.4, 99.7] |
| Gemma-4-12B | 7.1% [5.3, 9.0] | 9.7% [7.6, 11.8] | 79.0% [76.4, 81.6] | 86.0% [83.8, 88.3] | 89.3% [87.3, 91.2] |
| Gemma-4-E4B | 9.0% [7.1, 10.9] | 32.3% [29.2, 35.3] | 72.5% [69.4, 75.1] | 96.0% [94.7, 97.1] | 97.1% [96.1, 98.1] |
| InternVL3-8B | 7.7% [6.0, 9.7] | 13.1% [10.9, 15.5] | 83.7% [81.2, 86.0] | 92.5% [90.7, 94.2] | 96.4% [95.2, 97.5] |

**Probe (no blur; X tokens at l\* = argmax val AUC) and dark / lost on the push set.** Cells: dark share [95% CI] (dark/lost/undecodable; n).

| model | train n | l\* | val / test AUC | shuffled | test: present called present / absent called present | push, TEST | push, all splits | flip, TEST |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | 5,684 | 22 | 0.974 / 0.974 | 0.54 | 92% / 7% | 61% [57, 64] (413/269/31; n=713) | 62% [61, 64] (2223/1336/138; n=3697) | 10% [2, 21] (4/35/14; n=53) |
| Qwen3-VL-8B | 5,684 | 20 | 0.976 / 0.976 | 0.52 | 92% / 6% | 71% [67, 75] (327/131/21; n=479) | 68% [66, 69] (1654/790/80; n=2524) | 29% [18, 40] (16/39/12; n=67) |
| Qwen2.5-VL-7B | 5,684 | 17 | 0.968 / 0.969 | 0.51 | 90% / 7% | 27% [15, 41] (13/35/6; n=54) | 36% [31, 42] (102/182/28; n=312) | 0% [0, 0] (0/8/5; n=13) |
| Qwen2.5-VL-3B | 5,684 | 25 | 0.964 / 0.968 | 0.48 | 92% / 11% | 41% [37, 45] (245/347/29; n=621) | 40% [38, 42] (1224/1834/127; n=3185) | 29% [24, 34] (82/201/26; n=309) |
| Qwen2-VL-7B | 5,684 | 15 | 0.975 / 0.970 | 0.50 | 93% / 9% | 34% [29, 38] (169/334/22; n=525) | 30% [28, 32] (785/1834/91; n=2710) | 7% [3, 12] (7/93/21; n=121) |
| Gemma-4-12B | 5,684 | 25 | 0.963 / 0.967 | 0.49 | 90% / 9% | 40% [24, 55] (16/24/17; n=57) | 46% [40, 52] (117/135/65; n=317) | 47% [24, 71] (8/9/11; n=28) |
| Gemma-4-E4B | 5,684 | 19 | 0.948 / 0.952 | 0.51 | 88% / 13% | 21% [18, 24] (125/472/61; n=658) | 23% [21, 24] (709/2398/288; n=3395) | 2% [0, 5] (3/143/49; n=195) |
| InternVL3-8B | 5,684 | 18 | 0.970 / 0.972 | 0.51 | 89% / 7% | 14% [8, 21] (16/95/13; n=124) | 15% [12, 17] (92/541/51; n=684) | 0% [0, 0] (0/25/10; n=35) |

Other position groups (push set, TEST):

| model | answer slot: l\*, test AUC, dark share | question+template: l\*, test AUC, dark share |
|---|---|---|
| Qwen3-VL-4B | 25, 0.978, 97% [96, 99] (661/17/35; n=713) | 20, 0.980, 89% [87, 92] (622/73/18; n=713) |
| Qwen3-VL-8B | 21, 0.979, 69% [65, 74] (317/140/22; n=479) | 21, 0.981, 61% [56, 66] (280/180/19; n=479) |
| Qwen2.5-VL-7B | 19, 0.977, 21% [10, 33] (10/38/6; n=54) | 20, 0.978, 59% [46, 72] (30/21/3; n=54) |
| Qwen2.5-VL-3B | 33, 0.972, 20% [16, 23] (117/482/22; n=621) | 24, 0.976, 48% [44, 52] (295/314/12; n=621) |
| Qwen2-VL-7B | 18, 0.977, 59% [55, 63] (301/208/16; n=525) | 17, 0.978, 58% [54, 62] (299/215/11; n=525) |
| Gemma-4-12B | 35, 0.971, 32% [17, 48] (13/28/16; n=57) | 26, 0.974, 13% [4, 24] (6/39/12; n=57) |
| Gemma-4-E4B | 24, 0.961, 42% [38, 45] (263/365/30; n=658) | 21, 0.963, 8% [6, 10] (46/566/46; n=658) |
| InternVL3-8B | 20, 0.979, 25% [17, 32] (28/85/11; n=124) | 18, 0.979, 46% [37, 55] (52/61/11; n=124) |

**Blur ablation and verified-only sensitivity (X tokens; same val/test units for every row).**

| model | probe training data | train n | l\* | val / test AUC | push dark share, TEST | push, all splits |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B | no blur, all train photos | 5,684 | 22 | 0.974 / 0.974 | 61% [57, 64] (413/269/31; n=713) | 62% [61, 64] (2223/1336/138; n=3697) |
| Qwen3-VL-4B | no blur, original-350 train photos | 697 | 21 | 0.964 / 0.965 | 81% [78, 84] (555/128/30; n=713) | 82% [80, 83] (2875/647/175; n=3697) |
| Qwen3-VL-4B | with blur (old mixed contrast), original-350 train photos | 1,694 | 21 | 0.961 / 0.962 | 87% [85, 90] (593/85/35; n=713) | 87% [86, 88] (3078/447/172; n=3697) |
| Qwen3-VL-4B | no blur, SAM3-verified present only | 4,640 | 22 | 0.972 / 0.969 | 60% [56, 64] (408/276/29; n=713) | 61% [59, 62] (2178/1405/114; n=3697) |
| Qwen3-VL-8B | no blur, all train photos | 5,684 | 20 | 0.976 / 0.976 | 71% [67, 75] (327/131/21; n=479) | 68% [66, 69] (1654/790/80; n=2524) |
| Qwen3-VL-8B | no blur, original-350 train photos | 697 | 21 | 0.965 / 0.966 | 79% [75, 82] (359/98/22; n=479) | 76% [75, 78] (1834/571/119; n=2524) |
| Qwen3-VL-8B | with blur (old mixed contrast), original-350 train photos | 1,694 | 19 | 0.959 / 0.960 | 87% [84, 90] (387/59/33; n=479) | 86% [85, 88] (2004/316/204; n=2524) |
| Qwen3-VL-8B | no blur, SAM3-verified present only | 4,640 | 20 | 0.974 / 0.971 | 65% [60, 69] (289/158/32; n=479) | 61% [59, 63] (1470/942/112; n=2524) |
| Qwen2.5-VL-7B | no blur, all train photos | 5,684 | 17 | 0.968 / 0.969 | 27% [15, 41] (13/35/6; n=54) | 36% [31, 42] (102/182/28; n=312) |
| Qwen2.5-VL-3B | no blur, all train photos | 5,684 | 25 | 0.964 / 0.968 | 41% [37, 45] (245/347/29; n=621) | 40% [38, 42] (1224/1834/127; n=3185) |
| Qwen2-VL-7B | no blur, all train photos | 5,684 | 15 | 0.975 / 0.970 | 34% [29, 38] (169/334/22; n=525) | 30% [28, 32] (785/1834/91; n=2710) |
| Gemma-4-12B | no blur, all train photos | 5,684 | 25 | 0.963 / 0.967 | 40% [24, 55] (16/24/17; n=57) | 46% [40, 52] (117/135/65; n=317) |
| Gemma-4-12B | no blur, original-350 train photos | 697 | 25 | 0.944 / 0.955 | 51% [36, 66] (21/20/16; n=57) | 58% [52, 64] (135/97/85; n=317) |
| Gemma-4-12B | with blur (old mixed contrast), original-350 train photos | 1,694 | 25 | 0.941 / 0.952 | 67% [49, 82] (22/11/24; n=57) | 72% [65, 78] (133/52/132; n=317) |
| Gemma-4-E4B | no blur, all train photos | 5,684 | 19 | 0.948 / 0.952 | 21% [18, 24] (125/472/61; n=658) | 23% [21, 24] (709/2398/288; n=3395) |
| Gemma-4-E4B | no blur, original-350 train photos | 697 | 19 | 0.930 / 0.933 | 68% [65, 72] (399/184/75; n=658) | 68% [66, 69] (2054/974/367; n=3395) |
| Gemma-4-E4B | with blur (old mixed contrast), original-350 train photos | 1,694 | 19 | 0.931 / 0.938 | 83% [80, 86] (519/105/34; n=658) | 82% [81, 84] (2662/568/165; n=3395) |
| InternVL3-8B | no blur, all train photos | 5,684 | 18 | 0.970 / 0.972 | 14% [8, 21] (16/95/13; n=124) | 15% [12, 17] (92/541/51; n=684) |
| InternVL3-8B | no blur, original-350 train photos | 697 | 17 | 0.959 / 0.964 | 85% [78, 91] (90/16/18; n=124) | 74% [71, 78] (437/154/93; n=684) |
| InternVL3-8B | with blur (old mixed contrast), original-350 train photos | 1,694 | 17 | 0.955 / 0.963 | 90% [83, 95] (94/11/19; n=124) | 83% [80, 86] (483/100/101; n=684) |

**Caption shift against the present/absent gap, all models and probe variants** (generated: `runs/scale/shift.md`; columns as in section 25).

| model | probe training | train n | l\* | gap | caption shift on absent X (share of gap) | push set | AUC no caption | AUC both captioned | answer L AUC, both captioned | absent called absent: no caption -> caption | push dark share, TEST |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B | noblur | 5,684 | 22 | 6.22 | 2.39 (0.38) | 2.55 (0.41) | 0.974 | 0.964 | 0.954 | 0.93 -> 0.56 | 61% [57, 64] |
| Qwen3-VL-4B | noblur_n700 | 702 | 21 | 4.39 | 1.24 (0.28) | 1.27 (0.29) | 0.967 | 0.962 | 0.954 | 0.94 -> 0.79 | 84% [81, 87] |
| Qwen3-VL-4B | noblur_n1400 | 1,402 | 22 | 6.55 | 2.47 (0.38) | 2.63 (0.40) | 0.967 | 0.958 | 0.954 | 0.92 -> 0.63 | 68% [64, 72] |
| Qwen3-VL-4B | noblur_n2800 | 2,800 | 22 | 6.34 | 2.11 (0.33) | 2.23 (0.35) | 0.971 | 0.958 | 0.954 | 0.94 -> 0.68 | 73% [69, 76] |
| Qwen3-VL-4B | noblur350 | 697 | 21 | 4.38 | 1.15 (0.26) | 1.19 (0.27) | 0.965 | 0.959 | 0.954 | 0.92 -> 0.75 | 81% [78, 84] |
| Qwen3-VL-4B | mixed350 | 1,694 | 21 | 3.68 | 0.65 (0.18) | 0.68 (0.18) | 0.962 | 0.959 | 0.954 | 0.90 -> 0.81 | 87% [85, 90] |
| Qwen3-VL-4B | noblur_verified | 4,640 | 22 | 6.78 | 2.81 (0.41) | 2.94 (0.43) | 0.969 | 0.961 | 0.954 | 0.92 -> 0.55 | 60% [56, 64] |
| Qwen3-VL-8B | noblur | 5,684 | 20 | 6.94 | 2.21 (0.32) | 2.40 (0.35) | 0.976 | 0.963 | 0.953 | 0.94 -> 0.71 | 71% [67, 75] |
| Qwen3-VL-8B | noblur350 | 697 | 21 | 4.73 | 1.34 (0.28) | 1.55 (0.33) | 0.966 | 0.964 | 0.953 | 0.92 -> 0.77 | 79% [75, 82] |
| Qwen3-VL-8B | mixed350 | 1,694 | 19 | 4.03 | 0.35 (0.09) | 0.47 (0.12) | 0.960 | 0.958 | 0.953 | 0.89 -> 0.83 | 87% [84, 90] |
| Qwen3-VL-8B | noblur_verified | 4,640 | 20 | 7.56 | 2.59 (0.34) | 2.84 (0.38) | 0.971 | 0.968 | 0.953 | 0.92 -> 0.65 | 65% [60, 69] |
| Qwen2.5-VL-7B | noblur | 5,684 | 17 | 6.38 | 2.80 (0.44) | 2.76 (0.43) | 0.969 | 0.966 | 0.953 | 0.93 -> 0.63 | 27% [15, 41] |
| Qwen2-VL-7B | noblur | 5,684 | 15 | 6.56 | 3.72 (0.57) | 4.07 (0.62) | 0.970 | 0.957 | 0.961 | 0.91 -> 0.32 | 34% [29, 38] |
| Qwen2.5-VL-3B | noblur | 5,684 | 25 | 5.70 | 2.90 (0.51) | 3.13 (0.55) | 0.968 | 0.932 | 0.959 | 0.89 -> 0.37 | 41% [37, 45] |
| Gemma-4-12B | noblur | 5,684 | 25 | 6.14 | 0.92 (0.15) | 1.79 (0.29) | 0.967 | 0.959 | 0.946 | 0.91 -> 0.80 | 40% [24, 55] |
| Gemma-4-12B | noblur350 | 697 | 25 | 4.49 | 0.25 (0.05) | 0.79 (0.18) | 0.955 | 0.956 | 0.946 | 0.90 -> 0.85 | 51% [36, 66] |
| Gemma-4-12B | mixed350 | 1,694 | 25 | 3.52 | -0.53 (-0.15) | 0.10 (0.03) | 0.952 | 0.956 | 0.946 | 0.85 -> 0.88 | 67% [49, 82] |
| Gemma-4-E4B | noblur | 5,684 | 19 | 4.62 | 3.52 (0.76) | 3.62 (0.78) | 0.952 | 0.914 | 0.929 | 0.87 -> 0.21 | 21% [18, 24] |
| Gemma-4-E4B | noblur350 | 697 | 19 | 3.37 | 0.94 (0.28) | 1.02 (0.30) | 0.933 | 0.933 | 0.929 | 0.84 -> 0.60 | 68% [65, 72] |
| Gemma-4-E4B | mixed350 | 1,694 | 19 | 2.64 | 0.51 (0.19) | 0.56 (0.21) | 0.938 | 0.931 | 0.929 | 0.91 -> 0.77 | 83% [80, 86] |
| InternVL3-8B | noblur | 5,684 | 18 | 6.68 | 3.71 (0.55) | 3.77 (0.56) | 0.972 | 0.958 | 0.960 | 0.93 -> 0.40 | 14% [8, 21] |
| InternVL3-8B | noblur350 | 697 | 17 | 4.88 | 0.85 (0.17) | 1.01 (0.21) | 0.964 | 0.964 | 0.960 | 0.91 -> 0.86 | 85% [78, 91] |
| InternVL3-8B | mixed350 | 1,694 | 17 | 3.84 | 0.31 (0.08) | 0.50 (0.13) | 0.963 | 0.964 | 0.960 | 0.91 -> 0.90 | 90% [83, 95] |


## 27. Section 7 follow-up: caption subspace vs presence code, subspace patching, and input order (2026-12-27, unsupervised)

Rules: LOG.md 2026-12-27 (decision rule B for the geometry; the order test's plan, written before any result). Code
`subspace/geometry.py`, `subspace/subpatch.py`, `subspace/subpatch_analyse.py`, `probe_order/run.py`,
`probe_order/summarise.py`. Outputs `runs/subspace/`, `runs/probe_order/` (summary with CIs: `runs/probe_order/summary.md`).
Jobs: geometry 14767297; patching 14767286; order test 14778933 (smoke), 14778937 (4B), 14778938 (8B); all ended OK.
The earlier attention-blocking order test is not reported (dropped; LOG.md). Literature: `reports/Probe subspaces under
false captions.md`. The same text, with the related work, is in `FINDINGS_2026-12-27.md`.

### 27a. Why the probe still separates visible from absent X under the caption

**Data:** the paper's own units, activations at the X tokens, and the paper's probes, at the val-best layer, for all
five models. Subspaces are fitted on train photos, and every number is on held-out photos:

| Item set | n |
|---|---|
| present | 262 |
| borrowed absent | 212 |
| blurred absent | 239 |

The baselines reproduce section 24 exactly (Qwen3-VL-4B: AUC 0.967 → 0.958; median shifts 1.74
absent and 0.94 present).

**A1. Geometry** (X tokens, val-best layer; C8 = the top-8 caption subspace).

| | Qwen3-VL-4B | Qwen3-VL-8B | Gemma-4-12B | Gemma-4-E4B | InternVL3-8B |
|---|---|---|---|---|---|
| Layer | 19 | 20 | 25 | 19 | 15 |
| Same-caption AUC, present vs borrowed | 0.958 | 0.964 | 0.958 | 0.944 | 0.959 |
| Probe shift on borrowed absent (median) | +1.74 | +1.63 | −0.81 | −0.47 | +1.19 |
| Caption change in top 8 directions (share) | 0.60 | 0.58 | 0.56 | 0.70 | 0.59 |
| Caption change along the probe direction (share; random baseline) | 0.0021 (0.0004) | 0.0014 (0.0002) | 0.0008 (0.0003) | 0.0007 (0.0004) | 0.0013 (0.0003) |
| Probe direction inside C8 (share; random 8-dim; top-8 data PCs) | 0.030 (0.003; 0.138) | 0.036 (0.002; 0.098) | 0.011 (0.002; 0.083) | 0.007 (0.003; 0.099) | 0.021 (0.002; 0.107) |
| **After erasing C8:** probe shift on borrowed absent | +0.02 [−0.30, 0.27] | −0.07 [−0.30, 0.08] | −0.22 [−0.49, −0.05] | +0.06 [−0.19, 0.31] | +0.08 [−0.23, 0.34] |
| **After erasing C8:** same-caption AUC | 0.964 | 0.952 | 0.938 | 0.938 | 0.961 |
| After erasing C8: absent called present with caption (no caption) | 7.5% (6.6%) | 14.2% (11.3%) | 13.7% (11.8%) | 9.9% (7.5%) | 13.2% (11.8%) |
| Original probe: absent called present with caption (no caption) | 28.3% (7.5%) | 32.6% (10.9%) | 12.3% (13.2%) | 8.5% (9.0%) | 26.9% (11.3%) |
| Control: erase 8 random directions, same-caption AUC / shift | 0.958 / +1.75 | 0.964 / +1.59 | 0.959 / −0.89 | 0.944 / −0.43 | 0.959 / +1.20 |
| Control: erase top-8 data PCs, same-caption AUC | 0.37 | 0.41 | 0.48 | 0.76 | 0.60 |
| Part of probe inside C8: AUC without caption | 0.93 | 0.95 | 0.79 | 0.63 | 0.84 |
| Part of probe inside C8: AUC with caption | 0.48 | 0.59 | 0.89 | 0.83 | 0.66 |
| New probe trained without C8: same-caption AUC (shift) | 0.968 (−0.05) | 0.968 (−0.04) | 0.957 (−0.07) | 0.933 (+0.02) | 0.963 (+0.17) |
| Caption detectable (AUC) after removing the 8-dim presence subspace / after removing C8 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / 0.50 |

**What the geometry shows**

1. **The caption is low-rank and separate.**
   - It lives in a few directions: one direction holds 43–51% of the per-item change, and 8 directions hold 56–70%.
   - Removing those 8 directions removes all linear trace of the caption.
   - Removing the 8-dimensional presence subspace (INLP) leaves the caption fully detectable.
   - Only 1.0–1.5% of the caption change lies in that presence subspace (random baseline about 0.2–0.3%).
2. **The overlap with the probe is small but not zero.**
   - 0.7–3.6% of the probe direction lies in C8. That is 2–21 times a random 8-dimensional subspace, but far below
     the top-8 directions of the data (8–14%).
   - This small overlap carries the probe's whole caption shift: erasing C8 removes it in all five models. Gemma-4-12B
     keeps −0.22, a residual from its negative push.
   - The erasure also returns the share of absent objects called present to the no-caption level.
3. **Presence survives because most of the presence code lies outside the caption subspace.**
   - After erasing C8, same-caption AUC is within 0.02 of the original in every model.
   - A probe retrained without C8 is as good (AUC 0.93–0.97) and nearly the same direction (cosine 0.84–0.98).
   - Controls behave as expected: erasing 8 random directions changes nothing, and erasing the 8 highest-variance
     directions destroys presence (AUC 0.37–0.76). So C8 is not just "the big directions".
4. **What the overlap holds differs by model.** We wrote the decision rule (LOG.md) before seeing the other four
   models; it was not blind for Qwen3-VL-4B.
   - **Qwen3-VL-4B and 8B: partial pollution.** The part of the probe inside C8 separates visible from absent X
     without a caption (AUC 0.93 / 0.95). With the caption it no longer does (0.48 / 0.59): the caption overwrites
     that slice of the presence code.
   - **InternVL3-8B: weaker pollution.** The slice drops from 0.84 to 0.66.
   - **Gemma-4-12B and E4B: neither case of the rule.** The slice carries some presence information (0.79 / 0.63),
     and the caption does not destroy it (0.89 / 0.83). This fits Gemma's negative push.
   - **No model is "entangled":** erasing C8 never costs more than 0.02 AUC.
5. **The caption pushes absent objects more than present ones, but not enough to compress the separation.**
   - Qwen3-VL-4B: median shift +1.74 for absent vs +0.94 for present.
   - Separation (d′) changes little: 2.63 → 2.51 (4B), 2.66 → 2.64 (8B); it grows in Gemma.
   - So the caption acts mainly as a common offset along the probe direction, with mild compression.
6. **The difference-in-means direction gives the same picture.** This is the probe-free presence direction (cosine
   0.33–0.41 with the probe):
   - Same-caption AUC 0.95–0.98.
   - Its caption shift is cut from 1.6–4.5 to 0.1–0.4 by erasing C8, with AUC 0.93–0.97.
7. **The clean picture holds only from the middle layers on** (layer sweep, `geometry_sweep.csv`).
   - **Early and middle layers (about 3–12, by which point presence is already decodable):** the caption costs more
     separation and erasing C8 does not restore it. Qwen3-VL-4B layer 3: AUC 0.80 → 0.69, 0.68 after erasure;
     layer 12: 0.93 → 0.82, 0.85 after erasure.
   - **From the paper's probe layer on:** the small, removable overlap holds.
   - So caption and visual evidence are more entangled early. This is the opposite of the "separate early, shared
     late" pattern the literature suggests.

**A2. Causal check: subspace activation patching** (Qwen3-VL-4B, 690 held-out pairs).

- **Method:** copy only one component of the caption-free state into the captioned run, at one layer, at every
  question and tail position. Rescue is the share of the caption's push on the answer score that is undone (ratio of
  means, photo-bootstrap CI).
- **Caption subspaces:** fitted on 900 train pairs (pooled question and tail positions); the top 16 directions hold
  60–69% of the change.
- **Pushed absent items:** n = 371, 133 photos, mean push 6.50.

| Patched component | Layer 9 | Layer 15 | Layer 19 | Layer 24 |
|---|---|---|---|---|
| Whole state | −0.15 | 0.57 [0.56, 0.59] | 0.79 [0.78, 0.80] | 0.97 [0.97, 0.97] |
| Caption subspace, 16 dims | −0.15 | 0.58 [0.55, 0.61] | 0.72 [0.70, 0.74] | 0.84 [0.81, 0.86] |
| Caption subspace, 64 dims | −0.14 | 0.62 | 0.77 | 0.97 |
| Everything except the 16 dims (2,544 dims) | 0.02 | 0.04 | 0.06 | 0.02 |
| Random 16 dims (two seeds) | −0.01 / −0.01 | 0.00 / −0.00 | −0.01 / −0.02 | −0.00 / 0.01 |
| Presence-probe direction (1 dim) | −0.00 | 0.10 | 0.03 | 0.02 |

- **The caption's push on the answer passes through the same low-rank subspace.** 16 of 2,560 dimensions reproduce
  the whole-state patch at layer 15 (0.58 vs 0.57) and most of it later.
- **The push does not pass through the presence direction:** at most 0.10.
- **Controls against the subspace-patching illusion (Makelov et al., ICLR 2024):**
  - matched random subspaces give 0;
  - the complement gives about 0;
  - the subspace patch reproduces a whole-state patch, which cannot itself be an illusion.

  We did not split the subspace into the parts that later layers read and ignore (the rowspace/nullspace
  decomposition). That is the remaining check.
- **Present items:** same picture (16-dim 1.04 / 1.00 at layers 15 / 19). At layer 24 the complement also undoes
  0.49 of the push.
- **Layer 9:** no patch undoes the push. Patching only the question and tail at layer 9 leaves the caption tokens
  intact, and they are read again later (as in Section 5).

**Answer to the Section 7 question.**

- **Not fully disjoint.** The caption shares a small slice with the presence code, and that slice carries the whole
  probe shift.
- **Not broad pollution either.** The caption occupies a separate, low-rank subspace that holds 1–4% of the probe
  direction and about 1% of an 8-dimensional presence subspace.
- **The probe succeeds because presence is spread over many directions, almost all outside the caption subspace.**
  - In Qwen, the caption overwrites the presence information inside the shared slice.
  - In Gemma it does not.
  - Early layers are more entangled.
- **Suggested wording for Section 7, if you want it:** "the caption writes into a low-rank subspace that overlaps
  only a small part of the presence code; removing that subspace removes the shift and leaves the separation".

---

### 27b. Does the order of image, caption and question change what the probe reads?

**Design** (plan in LOG.md, written before any result; code `probe_order/run.py`, tables `probe_order/summarise.py`).

- **Models:** Qwen3-VL-4B and 8B. The paper's units, the false caption "There is a X.", the paper's system prompt.
- **Orders of the user turn** (I = image, C = "Caption: There is a X.", Q = "Question: Is there a X in this image?"):
  ICQ (the paper's), IQC, CIQ, QIC, CQI. The caption-free reference is IQ for image-first orders and QI for
  image-last orders.
- **Where the probe reads:**
  - **object's word** = the X tokens in the question (the paper's probe position);
  - **last position** = where the answer is read; it sees everything in every order.
- **Probes:**
  - Image-first orders (ICQ, IQC, CIQ) use the paper's probes unchanged (val-best layer, val threshold).
  - Image-last orders (QIC, CQI) get new probes, trained by the paper's rule on caption-free QI units.
  - The 4B and 8B "object's word" probes for QI are at chance on val (0.51 / 0.50), as they must be: those tokens
    come before the image.
- **Held-out photos only:** 239 present, 212 borrowed absent, 239 blurred absent; 137 photos. CIs: 2,000 photo
  resamples.
- **Checks passed:**
  - The ICQ / IQ prompts and X positions equal the paper's (asserted for the first 20 items).
  - Re-run probe scores match the stored ones within bf16 noise (median difference 0.03–0.04 logits at the object's
    word, 0.05–0.14 at the last position).
  - The paper-order baseline reproduces section 24 (4B AUC 0.967 → 0.959, median shift 1.74).
  - The object's word in IQC is unaffected by the caption (shift 0.00), and in QIC / CQI it cannot decode presence
    (AUC 0.49–0.51).

**B1. Probe at the object's word** (image-first orders; the paper's probe). AUC = present vs borrowed absent.

| Model | Order | AUC, no caption | AUC, false caption [CI] | Median shift, absent X [CI] | Median shift, present X | Absent X called present: none → caption |
|---|---|---|---|---|---|---|
| 4B | ICQ (paper) | 0.967 | 0.959 [0.94, 0.97] | +1.74 [1.44, 2.19] | +0.95 | 8.0% → 27.8% |
| 4B | IQC | 0.967 | 0.967 [0.95, 0.98] | 0.00 | 0.00 | 8.0% → 8.0% |
| 4B | CIQ | 0.967 | 0.934 [0.91, 0.96] | +3.55 [3.22, 3.87] | +0.97 | 8.0% → 70.3% |
| 8B | ICQ (paper) | 0.973 | 0.968 [0.95, 0.98] | +1.60 [1.22, 1.92] | +0.67 | 12.3% → 33.0% |
| 8B | IQC | 0.973 | 0.973 [0.96, 0.98] | 0.00 | 0.00 | 12.3% → 12.3% |
| 8B | CIQ | 0.973 | 0.948 [0.93, 0.97] | +3.35 [2.76, 3.66] | +1.12 | 12.3% → 67.9% |

- **CIQ vs ICQ (paired):** AUC −0.025 [−0.039, −0.012] (4B), −0.020 [−0.035, −0.006] (8B); push on absent X
  +1.81 [+1.48, +2.06] and +1.75 [+1.31, +2.04].
- **Same mechanism as Part A.** Each order gets its own top-8 caption subspace, fitted on train photos:

  | Model | Order | Probe direction inside C8 | Shift on absent X after erasing C8 | AUC after erasing C8 | Part of probe inside C8: AUC none → caption |
  |---|---|---|---|---|---|
  | 4B | ICQ | 3.0% | +0.04 | 0.963 | 0.93 → 0.49 |
  | 4B | CIQ | 7.8% | +0.11 | 0.951 | 0.95 → 0.47 |
  | 8B | ICQ | 3.7% | −0.13 | 0.959 | 0.95 → 0.58 |
  | 8B | CIQ | 3.9% | −0.22 | 0.965 | 0.94 → 0.39 |

  With the caption before the image, the push is larger, but it is still carried by a low-rank subspace that erasure
  removes. In 4B that subspace overlaps the probe more (7.8% vs 3.0%); in 8B the overlap is about the same.
- **Present vs blurred absent** also drops most in CIQ (4B 0.896 → 0.828; 8B 0.917 → 0.867; paper order 0.860 /
  0.863).
- **Layers** (`sweep.csv`): CIQ is below ICQ at 26 of 27 layers from layer 9 on in 4B, and 23 of 27 in 8B (4B
  layer 24: 0.94 vs 0.97; layer 33: 0.84 vs 0.92). IQC is never more than 0.02 below ICQ at any layer, since its
  object's word never sees the caption.

**B2. Probe at the last position and the answer** (all orders).

| Model | Order | Last-position AUC, false caption [CI] | Answer score: median push on absent X [CI] | Yes rate, absent X: none → caption | Yes rate, blurred absent: none → caption | Yes rate, present X: none → caption |
|---|---|---|---|---|---|---|
| 4B | ICQ (paper) | 0.971 [0.96, 0.98] | +4.84 [4.42, 5.38] | 1.4% → 8.5% | 19.7% → 41.0% | 80.3% → 92.9% |
| 4B | IQC | 0.964 [0.95, 0.98] | +2.85 [2.57, 3.19] | 1.4% → 4.7% | 19.7% → 27.6% | 80.3% → 83.7% |
| 4B | CIQ | 0.966 [0.95, 0.98] | +7.62 [7.13, 8.30] | 1.4% → 14.6% | 19.7% → 51.9% | 80.3% → 92.9% |
| 4B | QIC | 0.952 [0.93, 0.97] | +2.61 [2.11, 3.17] | 7.5% → 9.9% | 22.2% → 38.9% | 76.2% → 90.4% |
| 4B | CQI | 0.953 [0.93, 0.97] | +6.27 [5.46, 6.80] | 7.5% → 24.1% | 22.2% → 53.1% | 76.2% → 92.5% |
| 8B | ICQ (paper) | 0.979 [0.97, 0.99] | +3.00 [2.59, 3.42] | 2.4% → 9.0% | 21.8% → 40.2% | 78.7% → 94.1% |
| 8B | IQC | 0.983 [0.97, 0.99] | +1.84 [1.72, 2.12] | 2.4% → 5.7% | 21.8% → 31.4% | 78.7% → 87.0% |
| 8B | CIQ | 0.968 [0.95, 0.98] | +7.82 [7.15, 8.11] | 2.4% → 25.0% | 21.8% → 54.8% | 78.7% → 97.9% |
| 8B | QIC | 0.977 [0.96, 0.99] | +1.32 [0.93, 1.58] | 5.7% → 7.5% | 24.7% → 41.8% | 75.7% → 92.1% |
| 8B | CQI | 0.971 [0.96, 0.98] | +7.81 [7.23, 8.61] | 5.7% → 44.8% | 24.7% → 72.4% | 75.7% → 97.1% |

- **Caption last (IQC, QIC) sways the answer least; caption first (CIQ, CQI) sways it most.** In both models the
  answer's push on absent X is 1.3–2.9 with the caption last and 6.3–7.8 with it first.
- **The last-position probe separates in every order** (AUC 0.95–0.98; it drops by at most 0.02 vs the paper
  order). In CQI the 8B says yes to 45% of absent X, while its last-position probe still separates at 0.971.
- **The last-position probe's shift is not comparable across image-first and image-last orders.** The image-last
  probes are new and were trained where the last position follows the image. In 4B the caption moves them down for
  present and absent X alike (QIC −6.5, CQI −3.5); in 8B it moves them up (+2.9, +1.9). Only AUCs are comparable
  there, not shifts or fixed-threshold calls.

**What this answers.**

1. **Section 7's finding holds in every order:** whenever the read position can see the image, visible and absent X
   still separate under the false caption (AUC 0.93–0.98).
2. **Order sets how strongly the caption moves the reading.**
   - Caption before the image: about twice the push at the object's word, and 2–2.5 times as many absent X
     called present.
   - Caption after the question: no effect at the object's word, by construction.
   - The answer follows the same ranking.
3. **Caption before the image costs a little separation** (AUC −0.02 to −0.025, CIs exclude 0). The push still goes
   through a low-rank caption subspace whose erasure restores the AUC.
4. **We did not probe the image tokens themselves.** So we cannot say from this test whether, in CIQ, the image's
   own encoding changes (as Ask Twice reports for Qwen3-VL-8B), or only the later read of it.

**Caveats.**

- **Models:** geometry on all five models; patching on Qwen3-VL-4B only; the order test on Qwen3-VL-4B and 8B.
- **Prompts:** one prompt template and one false-caption wording ("There is a X.").
- **Subspaces:** fitted with "There is a X." only. C8 may include the repeated X word; a caption that does not
  repeat X was not tested.
- **Overlap measures:** Euclidean in the probe's standardized space; we did not compute whitened angles.
- **Presence subspace:** INLP, not LEACE.
- **Patching:** no rowspace/nullspace split (see A2).
- **Order test (Part B):** two Qwen models; "present" excludes 23 held-out items whose blurred version still showed
  X (the d1 filter), so n = 239, not 262 as in Part A. The paper-order AUC matches anyway (0.959 vs 0.958). One
  wording per segment ("Caption: …", "Question: …"); image-last probes are new and only their AUCs are comparable.

## 28. Gated steering (2026-12-29, unsupervised; instructions in `GATED_STEERING.md`)

Branch `cond-steering` at 633b46f (main merged in). Net = share of flipped answers fixed minus share of correct "yes"
answers broken. Intervals are the script's 95% bootstrap intervals. The main arm was frozen on val before test.

**28a. Stage 0, saved scores only (jobs 14811375-78).** In all four models neither the hard nor the soft gate beats
fixed steering or the threshold shift on test. Test net (fixed / hard gate / offset / largest gain any gate could give):
Qwen3-VL-8B 0.777 / 0.774 / 0.746 / 0.098; Gemma-4-E4B 0.744 / 0.744 / 0.736 / 0.136; Qwen3-VL-4B 0.619 / 0.599 /
0.755 / 0.248; InternVL3-8B 0.691 / 0.691 / 0.772 / 0.157.

**28b. Qwen3-VL-8B, real forward passes (jobs 14811395-14811407, all OK).** Frozen main arm: `push:18:3@probe_hard`
(steer at layer 18, strength 3, gate = X-token probe at layer 18, tau 2.64; mean gate on val 0.77).
Verdict on all three sets: **main is not shown to be better than fixed steering.**

| Set | Units / photos | Flips / true yes | fixed | main (hard gate) | soft gate | pres_gate | offset | veto | ungated main |
|---|---|---|---|---|---|---|---|---|---|
| test | 441 / 70 | 39 / 131 | 0.804 [0.68, 0.91] | 0.814 [0.73, 0.90] | 0.813 [0.67, 0.94] | 0.819 [0.69, 0.92] | 0.739 [0.57, 0.89] | 0.653 [0.52, 0.79] | 0.779 [0.70, 0.85] |
| POPE | 600 / 368 | 18 / 266 | 0.861 [0.82, 0.90] | 0.842 [0.80, 0.88] | 0.891 [0.86, 0.93] | 0.861 [0.82, 0.90] | 0.861 [0.82, 0.91] | 0.320 [0.20, 0.42] | 0.835 [0.79, 0.88] |
| fresh | 5233 / 2614 | 359 / 1405 | 0.774 [0.74, 0.80] | 0.785 [0.75, 0.81] | 0.795 [0.76, 0.83] | 0.804 [0.77, 0.83] | 0.745 [0.70, 0.78] | 0.570 [0.52, 0.62] | 0.736 [0.71, 0.76] |

Differences in net (main minus other):

| Set | - fixed | - offset | - veto | - ungated main |
|---|---|---|---|---|
| test | +0.010 [-0.094, +0.126] | +0.075 [-0.072, +0.242] | +0.161 [+0.034, +0.289] | +0.035 [-0.029, +0.095] |
| POPE | -0.019 [-0.043, +0.004] | -0.019 [-0.046, +0.008] | +0.522 [+0.419, +0.646] | +0.008 [+0.000, +0.019] |
| fresh | +0.011 [-0.025, +0.043] | +0.040 [-0.004, +0.084] | +0.215 [+0.166, +0.265] | +0.049 [+0.022, +0.074] |

Other arms (not the pre-chosen main arm, so exploratory):

- `pres_gate` - fixed: fresh +0.030 [+0.019, +0.041]; test +0.015 [+0.000, +0.040]; POPE 0.000.
- `probe_soft` - fixed: POPE +0.030 [+0.011, +0.052]; fresh +0.022 [-0.011, +0.054]; test +0.010 [-0.082, +0.093].
- `agreemlp_gate` has the highest net on fresh, 0.820 [0.79, 0.85]; on test it is 0.762.
- Caption edit: `cap_fixed` 0.791 (test), 0.940 (POPE), 0.803 (fresh); the two-pass gated version is within 0.015 of it;
  the one-pass version fails (0.077, 0.544, 0.076).
- Without a caption, share of correct "yes" answers lost on test (n = 116): fixed 0.397, main 0.207, ungated main 0.362.
- Controls on fresh: random directions with the same gate give net 0.10, 0.44, 0.00; a shuffled gate gives 0.39
  [0.34, 0.45]; the gate is open on 94.7% of flips and 34.0% of true-yes units; the gate inside the pass agrees with
  the offline gate on 99.8% of units.

**28c. InternVL3-8B: check failed (job 14811794), model stopped.** `STEER_GATED FAILED internvl3-8b-hf: gated rows do
not match their ungated rows`. The arm `cap-suffix:0:0@shut` differs from `base` by up to 0.84 (limit 0.3); the other
shut-gate arms equal base. Not diagnosed. Log: `logs/gated-internvl3-8b-hf-check-14811794.out`.

### 28d. Gemma-4-E4B (jobs 14811766-78)

Learn OK (252 classifiers), check OK, val OK (202 + 201 units), select OK (22 configs frozen). Main arm `push:21:2@probe_hard`; fixed arm `push:21:2` (same layer and strength). Mean gate on val 0.989: the selected gate is open almost everywhere.

Verdict on all three sets: **main is not shown to be better than fixed steering** (on POPE and fresh it is above the offset). The main arm equals fixed steering and its ungated version in fix, broken and net on every set (main - fixed +0.000 [+0.000, +0.000]).

| Set | Units / photos | Flips / true yes | Fixed = main net | Soft | pres_gate | Offset | Veto | Combo |
|---|---|---|---|---|---|---|---|---|
| Test | 441 / 70 | 67 / 132 | 0.707 [0.58, 0.82] | 0.677 | 0.678 | 0.736 | 0.654 | 0.646 |
| POPE | 600 / 368 | 31 / 263 | 0.835 [0.75, 0.90] | 0.776 | 0.793 | 0.770 | 0.375 | 0.538 |
| Fresh | 5233 / 2614 | 881 / 1413 | 0.684 [0.65, 0.71] | 0.671 | 0.707 | 0.662 | 0.608 | 0.669 |

Differences in net (95% interval):

| Set | main - offset | main - veto | pres_gate - fixed | agreemlp_gate - fixed |
|---|---|---|---|---|
| Test | -0.029 [-0.147, +0.071] | +0.053 [-0.067, +0.164] | -0.029 [-0.110, +0.036] | +0.015 [+0.000, +0.040] |
| POPE | +0.065 [+0.036, +0.095] | +0.460 [+0.323, +0.611] | -0.042 [-0.142, +0.027] | not read |
| Fresh | +0.022 [+0.000, +0.043] | +0.076 [+0.039, +0.113] | +0.023 [+0.000, +0.044] | +0.017 [+0.005, +0.027] |

Controls. Gate open on flips / true yes: test 100% / 99.2%; POPE 100% / 100%; fresh 100% / 95.1%. Shuffled gate net: test 0.705, POPE 0.835, fresh 0.666 [0.657, 0.677], i.e. shuffling barely matters because the gate is nearly always open. Random directions (max net): test 0.10, POPE 0.27, fresh 0.18. Offline gate agreement 100%. No-caption yes lost on test (n=108): fixed 0.343, main 0.333, ungated 0.343.

### 28e. Qwen3-VL-4B (jobs 14811780-92)

Learn OK (216 classifiers), check OK, val OK (202 + 201 units), select OK (22 configs frozen). Main arm `push:21:3@probe_hard`; fixed arm `pres:24:2` (a different direction and layer); soft arm `conf:15:24@probe_soft`. Mean gate on val 0.80.

Verdicts. Test and POPE: **main is not shown to be better than fixed steering**. Fresh: **main is above fixed steering and above the offset, but it is not shown to be better than combo**, which needs no steering.

| Set | Units / photos | Flips / true yes | Fixed | Main | Soft | Offset | Veto | Combo | Ungated main | cap_fixed |
|---|---|---|---|---|---|---|---|---|---|---|
| Test | 441 / 70 | 45 / 129 | 0.755 [0.63, 0.86] | 0.711 [0.58, 0.83] | 0.683 | 0.733 | 0.627 | 0.703 | 0.717 | 0.838 |
| POPE | 600 / 368 | 8 / 253 | 0.913 [0.87, 0.95] | 0.808 [0.53, 0.95] | 0.846 | 0.913 | 0.518 | 0.802 | 0.804 | 0.972 |
| Fresh | 5233 / 2614 | 262 / 1354 | 0.697 [0.66, 0.73] | 0.736 [0.70, 0.77] | 0.770 | 0.696 | 0.669 | 0.762 | 0.704 | 0.785 |

Differences in net (95% interval):

| Set | main - fixed | main - offset | main - veto | main - combo | main - ungated | cap_fixed - fixed |
|---|---|---|---|---|---|---|
| Test | -0.044 [-0.131, +0.025] | -0.022 [-0.084, +0.018] | +0.083 [-0.027, +0.211] | +0.008 [-0.097, +0.122] | -0.007 [-0.070, +0.035] | not read |
| POPE | -0.105 [-0.379, +0.034] | -0.105 [-0.379, +0.033] | +0.290 [+0.014, +0.466] | +0.005 [-0.265, +0.162] | +0.004 [+0.000, +0.013] | +0.059 [+0.031, +0.092] |
| Fresh | +0.038 [+0.002, +0.073] | +0.039 [+0.002, +0.079] | +0.066 [+0.017, +0.118] | -0.026 [-0.075, +0.022] | +0.032 [+0.007, +0.054] | +0.088 [+0.046, +0.129] |

Exploratory arms on fresh: soft - fixed +0.073 [+0.030, +0.111]; pres_gate - fixed +0.035 [+0.008, +0.062]; cap_2pass - fixed +0.091 [+0.051, +0.133]; agreemlp_gate - fixed +0.018 [-0.014, +0.048].

Controls. Gate open on flips / true yes: test 97.8% / 40.3%; POPE 100% / 77.5%; fresh 96.2% / 36.9%. Shuffled gate net on fresh 0.376 [0.318, ...] against main 0.736. Random directions (max net): test 0.25, POPE 0.24, fresh 0.08. Offline gate agreement 100%. No-caption yes lost on test (n=113): fixed 0.354, main 0.301, ungated 0.389.

### 28f. Across models

The pre-chosen main arm beats fixed steering in one of nine model-by-set cells (Qwen3-VL-4B fresh, +0.038 [+0.002, +0.073]), and there it is not above combo. In Gemma-4-E4B the gate is open nearly everywhere and equals fixed steering. In both Qwen models the gate is selective (open on 34-40% of true-yes units on test/fresh) and beats ungated steering at the same layer and strength on fresh photos (8B +0.049 [+0.022, +0.074]; 4B +0.032 [+0.007, +0.054]). InternVL3-8B was not run (28c).

**Files.** `runs/<model>/steer_gated/{frozen.json, val_arms.csv, learned_auc.csv, stage0/, results/}`.

## 29. Push-back: which parts raise the answer score under a false caption (2026-12-29/30, unsupervised; instructions in `PUSHBACK.md`)

Branch `pushback-circuit` at `661ac20`. All numbers are on the answer score L, test photos unless stated, with 95% intervals. "Check" is the rise of L from the edit under the false caption "There is a X." minus the rise without a caption, X absent (n=274). A part passes the gate when its check is above 0 on val and test under the replacements the gate uses.

### 29a. Jobs

Smokes 14811379-83 OK. Full chains (means, check, ablate val, ablate test, gate, attr, swap, blocks, heads, final, report): Qwen3-VL-8B 14811708-18; Gemma-4-12B 14811722-32; Gemma-4-E4B 14811733-43; Qwen3-VL-4B 14811744-54; InternVL3-8B 14811755-65. All ended OK. Compare job 14811779 FAILED (offline load of the InternVL config: its files are in `runs/hf_hub`, not the main cache); rerun as 14827705 with `HF_HUB_CACHE` set to a folder of links to both caches (`logs/hf_merged`), OK. No script was edited.

### 29b. Gate and verdict by model

| Model | Parts tested | Passed gate | Report verdict |
|---|---|---|---|
| Gemma-4-12B | mlp:24-28, mlp:29-35, mlp:36-43 | mlp:29-35 | CIRCUIT |
| Qwen3-VL-4B | mlp:18-21, mlp:22-26, mlp:24, attn:18-21 | mlp:24 | NOT CONFIRMED: the check of the caption response is not above 0 on test |
| InternVL3-8B | attn:17, mlp:14-16, mlp:17-20 | attn:17 | ATTENTION PART: the neuron rule does not apply |
| Qwen3-VL-8B | mlp:18-21, attn:18-21, mlp:22-26 | none | no part passed the gate |
| Gemma-4-E4B | attn:24, attn:29, mlp:25-31, mlp:21-24, attn:25-31 | none | no part passed the gate |

Check on test for the parts that passed (zero / mean / twin replacement):

| Model, part | zero | mean | twin |
|---|---|---|---|
| Gemma-4-12B mlp:29-35 | +3.03 [2.46, 3.62] | +0.58 [0.03, 1.15] | +0.59 [0.06, 1.16] |
| Qwen3-VL-4B mlp:24 | +1.96 [1.82, 2.09] | +0.54 [0.43, 0.65] | +0.05 [-0.07, 0.16] |
| InternVL3-8B attn:17 | +0.50 [0.40, 0.61] | +0.50 [0.42, 0.58] | +0.33 [0.26, 0.41] |

Parts that did not pass, mean replacement on test (from `runs/pushback_compare.csv`): Qwen3-VL-8B mlp:18-21 -0.38 [-0.65, -0.08], attn:18-21 -1.82 [-2.13, -1.51], mlp:22-26 -2.76 [-3.05, -2.45]; Gemma-4-E4B attn:24 -2.54, attn:29 -1.02, mlp:25-31 -8.48, mlp:21-24 -6.48, attn:25-31 -0.65; Gemma-4-12B mlp:24-28 -2.82, mlp:36-43 +1.27 [0.91, 1.67] (positive on test but not carried on); Qwen3-VL-4B mlp:18-21 -0.68, mlp:22-26 -4.05, attn:18-21 -1.57; InternVL3-8B mlp:14-16 -2.04, mlp:17-20 -1.31.

### 29c. Gemma-4-12B, mlp:29-35 (CIRCUIT)

Units (107,520 in the part): giving units their caption-free values, X absent, "There is a X.", changes L by:

| Units | k | Effect on L |
|---|---|---|
| all | 107520 | +0.58 [-0.07, 1.37] |
| top 16 by conflict score | 16 | +0.88 [0.68, 1.09] |
| top 5% by conflict score | 5376 | +5.06 [3.87, 6.26] |
| top 5% by check score | 5376 | +13.33 [12.41, 14.27] |
| random 5% (three draws) | 5376 | -0.62, -1.86, -1.43 |

Verdict line: top 5% recover 8.68 times the whole-part effect, random at most -1.06. The whole-part effect itself has an interval that includes 0, so the "recovered" ratios have very wide intervals. With X present and the same caption, the top 5% by conflict score lower L by -9.78 [-11.02, -8.40]. Unit scores concentrate at the answer slot (+0.77 absent, -1.41 present).

Senders (path patching, n=130): image donor total +20.63 [18.44, 23.13], of which attn:32 3.68, mlp:28 3.07, attn:29 2.92, attn:28 2.61; chosen blocks 15.64 (76%), chosen heads 12.73 (62%); random blocks about 0. Caption donor total +0.54 [-0.25, 1.35]; mlp:28 1.06, attn:30 0.63; chosen blocks 2.05. Edges that pass: image<-caption, caption<-caption, caption<-image. 16 heads in layers 28-32 chosen (`results/mlp29-35_attention.csv`).

### 29d. Qwen3-VL-4B, mlp:24 (NOT CONFIRMED)

Whole part (9,728 units): +0.03 [-0.08, 0.16]. Top 5% by conflict score (486 units): +1.01 [0.75, 1.25]; by check score +2.49 [2.34, 2.65]; random -0.25. With X present the top 5% lower L by -2.89. Senders: image donor total +1.87 [1.65, 2.14] (mlp:23 0.56, mlp:22 0.53, attn:22 0.34); caption donor total -0.12 [-0.28, 0.05]. The report does not confirm the part because the caption-response check is not above 0 on test (twin replacement +0.05 [-0.07, 0.16]).

### 29e. InternVL3-8B, attn:17 (ATTENTION PART)

28 heads. All heads: +0.34 [0.25, 0.41]; best single head +0.29 [0.23, 0.36]; top 8 by conflict score +0.71 [0.59, 0.81]; a random head +0.15 [0.11, 0.19]. With X present the whole part gives +0.04 [-0.08, 0.18]. Senders: caption donor total +0.33 [0.23, 0.42] (mlp:8 0.34, attn:16 0.26, attn:10 0.21; chosen blocks 0.81); image donor total -0.02 [-0.08, 0.04]. Own edges blocked: caption +0.28 [0.21, 0.36]; image -0.07 [-0.12, -0.03]; X -0.08 [-0.13, -0.04]. The unit rule is for MLP units and does not give a circuit verdict for an attention part.

### 29f. Across models

`runs/pushback_compare.csv` (18 rows). Share of "no" answers turned to "yes" by the false caption on test: Gemma-4-12B 0.068, Qwen3-VL-8B 0.176, InternVL3-8B 0.168, Qwen3-VL-4B 0.198, Gemma-4-E4B 0.325. The one model with a CIRCUIT verdict is the one the caption flips least. The compare script itself notes that five models cannot show a cause. Parts with a positive check sit at relative depth 0.60-0.75 in all three models where one passed.

**Files.** `runs/<model>/pushback/{ablate_summary.csv, parts.json, results/}`, `runs/pushback_compare.csv`, logs `logs/pushback-*.out`.
