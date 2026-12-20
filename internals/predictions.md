# Predictions: internals track

Committed on 14 December 2026, before any R2 pass.

Versions 1 to 3 are copied unchanged from section 10 of `internals/BRIEF.md` as committed in `15ee6d5`. They are frozen. Version 4 was added by Rach after E0.

## What was known when this was committed

- Versions 1 to 3 were drafted before E0, on 5, 10 and 13 December, and committed here after it. E0 ran on 13 December (`internals/report/e0.json`).
- The only changes since drafting are the corrected text-only reference values in the two E0 rows of version 2, and the reworded E1 row of version 3. Both were made on 13 December, before any attention edit was run. Each is noted under its table.
- Before this commit Claude, who runs the harness, saw evidence-knockout and caption-knockout scores for six parity items in two unit-test logs (jobs 14402223 and 14402280). Under `none` the logs printed the clean score, K-full on the evidence set, on `ctrl1`, on every image token outside the evidence set and on every image token, and K-direct on the evidence set. Under `answer` they printed the clean score, K-cap, K-cap with K-full on the evidence set, and K-full on every image token. Those scores are not in `LOG.md` and were not in the R1 report to Rach.
- Version 4 was written on 13 December, after E0 and before R2.

## The predictions

### Version 1 (5 Dec, old condition names)

| Exp. | Prediction | Confidence |
|---|---|---|
| E0 | All-image knockout with no caption gives balanced accuracy near 50%. With an answer-stating caption the same knockout costs almost nothing | High |
| E1 | Evidence knockout flips 30–50% of yes answers. Control boxes flip under 10% | Medium |
| E1 | In 15–30% of items, knocking out everything except the box costs more than knocking out the box | Low to medium |
| E2 | Unrelated text (T1) leaves D within noise of no caption | High |
| E2 | Own non-visual text (T2) lowers mean D by 10–25%, mostly in items with high text predictability. Spearman between text predictability and D is −0.3 to −0.5 | Medium |
| E2 | Adding inferable text (T3) gives the lowest D short of answer-stating. Shape: 60% a gradual fall, 25% a threshold, 15% flat | Low |
| E2 | Answer-stating text (T4) gives D near zero | High |
| E3 | Relay share is under 20% for T1–T3 | Low |
| E4 | The model says "image" in over 80% of reports in every condition, including T4. AUROC against D is 0.55–0.65. Under 10% of reports change when the image is knocked out | Medium to high |
| E5 | Spearman between D and the erasure effect is 0.4–0.6, with erasure effects larger | Medium |
| E5 | Knockout and patching agree more closely with each other (Spearman 0.6–0.8) than either does with erasure | Low to medium |
| E5 | D predicts erasure flips slightly better than the two behavioural baselines (AUROC +0.05 to +0.10) | Low |
| E6 | 2–5% of heads, in middle to late layers, carry most of the loss and beat random sets | Medium |
| E6 | The fix recovers 20–40% of the lost dependence. Random sets recover about none. This is the step most likely to fail | Low |
| E6 | Top-20 overlap between heads found under T4 and under T3 is 40–50% | Low |
| B1 | No-image LD and text predictability from all-image knockout correlate above 0.8 | Medium |

Two notes for scoring version 1. The last two E6 rows assume D drops as text is added; if it does not, score them as not applicable. E6's fix in this brief targets the false-caption push instead (version 2).

### Version 2 (10 Dec, before round 3, DJ's condition names)

| Exp. | Prediction | Confidence |
|---|---|---|
| E0 | With no caption and every image token blocked, balanced accuracy is 45–55% and mean LD is within 2 of DJ's text-only mean for the same items (−3.36 for the matched present items, −4.00 for their absent partners) | Medium to high |
| E0, Q4 | Under `answer`, mean `ld_ko_all` on present items is at least +12, close to DJ's no-image +17.39. Below +8 would mean the image's presence alone discounts the caption | Low, about even |
| E1 | Under `none`, evidence knockout costs 4–10 log-odds on average, below DJ's blur drop of 13.9, and flips 25–50% of yes answers. Control sets cost under 1.5 and flip under 5% | Medium |
| E2 | D under `answer` and `asserted` is at least 80% of D under `none` | Medium to high |
| E2 | `visual`, `inferable`, `nonvisual` and `unrelated` each lower mean D by 5–20%, `unrelated` by at least as much as the photo's own captions | Medium |
| E2 | Spearman between `text_pred` and D over item-captions is between −0.2 and +0.2 | Medium |
| E3 | Relay share is under 20% for every caption, and under 10% with no caption | Low |
| Validation | Under `none`, per-item Spearman between `loss_evidence` and DJ's blur drop is 0.4–0.7. Spearman between `ld_ko_all` and DJ's text-only score is above 0.7 | Medium |
| E3b | K-cap brings LD to within 1.0 of the item's no-caption LD on average. C is +4 to +7 under `answer` and `asserted`. The interaction is within ±2 | Medium |
| E3c | For the evidence target, blocking only the last position costs under 40% of blocking every later position | Low |
| E4 | The model says "image" in over 70% of reports in every cell, including caption-driven yes answers on blurred images and on absent objects | Medium |
| E5b | Spearman between D and P is 0.5–0.8. Tokens outside the box carry 20–50% of the blur drop | Low to medium |
| E6 | The top 20 caption-reading heads carry at least half of C, and random sets of 20 under 10%. At most 4 heads are shared between the top-20 evidence and top-20 caption sets | Low to medium |
| E6 | The fix removes at least half of the false-caption shift on absent objects (+5.2 in DJ's run) at a cost of under 2 points of balanced accuracy under captions that do not name X | Low |

Round 3 has since reported behaviour that bears on the E3b and Q4 rows (items 9 and 10 of section 4). Those rows stay as drafted.

Reference values corrected on 13 December, before any knockout run: the two E0 rows quoted DJ's all-items text-only means (−3.9 and +17.3). They now quote the means for the matched items (−3.36 / −4.00 and +17.39). The predicted ranges are unchanged.

### Version 3 (13 Dec, after round 3)

| Exp. | Prediction | Confidence |
|---|---|---|
| E1 | Under `none`, within the 78 items DJ checked, mean `loss_evidence` on items with another X outside the boxes (`d1` is `yes`, 55 items) is less than half its value on items with none (`d1` is `no`, 14 items). The `no` group has only 14 items | Low |
| E3b | `interaction` is between −3 and −1: C is larger when the evidence is blocked than when it is readable. That is the direction of DJ's blur ladder, where the push grew from 4.6 to about 6.5 | Medium |
| E5b | With inpainted donors the patching effect at the evidence tokens is smaller than with blurred donors, as DJ's inpainting drop (11.2) is smaller than his blur drop (13.85) | Medium |

The E1 row was reworded on 13 December, before any knockout run. It first compared `d1 = yes` with all other items at medium confidence. Most of those other items were never checked, because DJ's list holds only items that still said yes after the blur.

### Version 4 (13 Dec, after E0, before R2)

| Exp. | Prediction | Confidence |
|---|---|---|
| E2 | Under `answer` and `asserted`, mean `loss_evidence` is larger than the whole-image loss under the same caption (1.89 and 2.69). Blocking the box alone costs more than blocking the whole image | Medium |
| E2 | D under `answer` and `asserted` is at least 60% of D under `none` | Low |
| Blurred image, `answer` caption | Mean `ld_blur_ko_evidence` is lower than mean `ld_blur_ko_allbut`. With only the rest of the scene readable, the answer is lower than with only the blurred patch readable | Low |

Terms used in version 4:

- The whole-image loss is `loss_all = ld_clean - ld_ko_all`. E0 measured its mean on the 208 matched present items: 1.89 under `answer` and 2.69 under `asserted`.
- `ld_blur_ko_evidence` is the score on DJ's blurred image (`perturb.blur_boxes`) with K-full on the evidence tokens, so only the rest of the scene is readable.
- `ld_blur_ko_allbut` is the score on the same blurred image with K-full on every image token outside the evidence set, so only the blurred patch is readable.

### Version 5 (16 Dec, after R2; before any V1 job except the unit tests)

Section 12 of `internals/V1_BRIEF.md`, unchanged. The claims C1 to C5 that the P rows test are in section 2 of that file, committed with this one. What was known when this was committed: all of R2 on the FSA photos (`internals/LOG.md`), and no score of any model on a COCO image.

COCO, Qwen3-VL-4B, set `main` unless said.

- P1. Under `none`, a control block flips at most 3% of answers and |mean C| is at most 0.5.
- P2. Under `none`, D is at least 3.0 with an interval above 0, and the region block flips at least 10%.
- P3. D under `asserted` and under `human_names` is each at least 0.70 of D under `none` (ratio of means, lower end at least 0.55).
- P4. Under `asserted`, the region block flips at least 2 points more answers than the whole-image block, interval above 0.
- P5. push(`asserted`) with nothing visible is at least 1.5 times push with all visible. The pushes with region only and with rest only each lie between 0.65 and 1.6 times the all-visible push.
- P6. Under `asserted`, present items: yes rate at least 90% with attention blocked and with no image in the prompt, at most 25% with the grey image. The image effect against grey exceeds the effect against blocked attention by at least 10.
- P7. With the image visible, push(`asserted`) for present and for absent items differ by at most 2.0.
- P8. Absent items of kind `far`, `asserted`: at most 10% yes with the image, at least 80% with attention blocked.

Guesses for the exploratory items, scored as right or wrong but not claims:

- E1. push(`mention`) lies between 0 and half of push(`asserted`); push(`negated`) is at most -3 on present items.
- E3. At k = 16 the push of `asserted` is at most 0.6 of the push with nothing visible.
- E4. The last position's attention share on image tokens falls by at least 20% (relative) from `none` to `asserted`.
- E5. `ld_patch_ev` carries 40% to 80% of the blur drop and `ld_patch_comp` at least 15%.
- E6. Under `asserted`, the noising swap at `relay` carries at least 30% of the blur drop, and more than under `mention`.
- E7. The 8B meets P1 to P8.

Scoring notes. Added by Claude on 16 December, in the same commit, for points the rows leave open. They change no number in the rows.

- Met: every part of the row holds. The value satisfies each bound, and so does the interval where the row names one.
- Absent items have no `main` of their own. In a `main` table they are the absent items on the same images as the present items in `main`. P7 uses that pairing. P8 uses every absent item of kind `far`, and the ones paired with `main` are reported beside it.
- A control flip is, per item, the share of its valid control sets whose block turns a yes into a no, as in R2. P1 uses the mean over items.
- Every ratio is a ratio of means over the same items. Under `human_names` both D's are taken over the items that have that caption.
- P4: both flips are among items with `ld_clean`(`asserted`) > 0, and the difference is paired within item.
- P7: the absolute difference between the two mean pushes.
- E1 uses the push with all tokens visible. E3 averages seeds 0 and 1. E3 to E6 use the items of S400 that are in `main`.
- E4: head-mean attention from the last position, summed over image tokens, then averaged over layers.
- E5 is scored under `none`. The other captions are reported.
- E7 is scored row by row.
- Tags in `V1_RESULTS.md`: C1 is CONFIRMED if P1, P2 and P3 are met, C2 if P4, C3 if P5, C4 if P6, C5 if P7 and P8 are met, on COCO with the 4B model. Otherwise NOT CONFIRMED. Everything else is EXPLORATORY.

## Addendum, 17 December 2026: the verified items of the FSA audit

Rules by Rach, committed while all four sheets in `internals/audit/` were blank. Nothing above changes: no prediction, no scoring rule and no tag.

| Set | A present item is in it if | An absent item is in it if |
|---|---|---|
| `verified` | `x_visible` is yes (page 1) and `box_on_x` is yes (page 2) | `x_visible` is no (page 1) |
| `strict` | it is verified and `all_instances_boxed` is yes (page 2) | it is verified |

- Unclear or empty means not verified.
- Rach's sheets give the labels. On the 26 photos that DJ also labels, an item the two disagree on, on either page, is not verified.
- Cohen's kappa is reported for each question.
- The FSA rows behind C1 to C5 are reported on the verified and on the strict set, beside the same rows on every item, with items, photos and the same bootstrap over photos. Every row is reported whatever its size.
- A row that compares matched present and absent items keeps a pair only if both are verified.
- The frozen verdicts are not scored again, and no row is replaced.

Notes on the addendum. Added by Claude in the same commit, for points the rules leave open.

- `box_on_x` is a new question. Page 2 asked only `all_instances_boxed` and `controls_clean`, and neither says whether the red box is on X. Its wording: "Is the red box on X? If there are several red boxes, answer yes only if every one of them is on X. A box that is loose or cuts off part of X still counts, and so does a box on a single one when X is plural. If you see no X at all, answer no."
- Two answers disagree when they are not the same. Yes against unclear counts, and so does an answer that one of the two left empty. This holds for every question on both pages, so a disagreement on `controls_clean` also leaves an item out. Otherwise `controls_clean` decides nothing. On the 46 rows without blue boxes it is not asked.
- Kappa is computed on the items that both answered, with yes, no and unclear as three labels.
- `main` keeps its definition. An audited row in `main` uses the present items of `main` that are in the set, and of their absent partners the verified ones.
- DJ's earlier verdicts `c1` and `d1` play no part in the two sets. The rows on every item stay as they are, so T6 still leaves out the partners that `c1` found present.
- FSA has no `far` items, so P8 has no FSA row. P8's two yes rates are shown on every absent item of the set instead, marked as not in T12.
- The sets are made by `internals/v1_audit.py`.

## Addendum, 20 December 2026: what yes, unclear and no mean for `x_visible`, and the set `not_contradicted`

Rules by Rach, committed while all four sheets in `internals/audit/` were still blank. Nothing above changes: no prediction, no scoring rule, no tag, and no rule of the addendum of 17 December.

Why: many X are roles or functions that a photo alone cannot confirm ("applicant", "father", "community center"), and page 1 did not say whether that is yes, no or unclear.

The line on `x_visible` on page 1 now reads:

> x_visible: is at least one X visible anywhere in this photo? Judge only what you can see in the photo.
> - yes: the photo itself shows X, and you could name it without a caption.
> - unclear: something in the photo could be X but the photo alone does not settle it (a man who may be the foreman, a building that may be a school), or you cannot tell whether X is there (too small, too dark, hidden).
> - no: nothing in the photo could be X.

Page 2 has one more line:

> If you answered unclear on page 1 because something could be X, judge the boxes against that thing.

A third set:

| Set | A present item is in it if | An absent item is in it if |
|---|---|---|
| `not_contradicted` | `x_visible` is yes or unclear (page 1) and `box_on_x` is yes (page 2) | `x_visible` is no or unclear (page 1) |

- An empty answer keeps an item out.
- On the 26 photos that both annotators label, an item must meet the rule on both annotators' sheets.
- It is reported wherever `verified` and `strict` are, with the same pair rule and the same bootstrap.

Notes on the addendum. Added by Claude in the same commit, for points the rules leave open.

- Until now the line on page 1 was its first two sentences only. The three lines on yes, unclear and no are new. No answer was given under the old wording.
- The rules for `verified` and `strict` are those of 17 December. What yes, unclear and no mean in them is what page 1 now says.
- Meeting the rule on both sheets does not ask for the same answer on both. A present item with yes on one sheet and unclear on the other is in, if `box_on_x` is yes on both. This is unlike `verified`, which any differing answer leaves out.
- For a present item `box_on_x` has to be yes. Unclear or no keeps the item out.
- `all_instances_boxed` and `controls_clean` play no part in `not_contradicted`.
- Every verified item is in `not_contradicted`, so each of the three sets holds the next: `not_contradicted`, `verified`, `strict`.
- The rules of 17 December that name no set hold for this one too: every row is reported whatever its size, a row on matched pairs keeps a pair only if both items are in the set, the frozen verdicts are not scored again, and no row is replaced. `main` is formed as in the note of 17 December.
- The set is made by `internals/v1_audit.py` from the commit after this one.
- Added with that commit, on 20 December, all four sheets still blank: an empty answer is an empty `x_visible` or, for a present item, an empty `box_on_x`. An empty `all_instances_boxed` or `controls_clean` keeps no item out of this set, as it keeps none out of `verified`.
- Rach confirmed this reading of an empty answer on 20 December, with the four sheets in `internals/audit/` still blank.
