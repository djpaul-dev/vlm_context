# V1 results

- **CONFIRMED (C1).** Under “There is a X.”, blocking X's region net of a control block costs 1.04 [1.02, 1.05] times what it costs with no caption (COCO, 4B; `main`, 932 items, 932 images). P1 met, P2 met, P3 met.
- **CONFIRMED (C2).** Under “There is a X.”, blocking X's region flips this many more answers than blocking the whole image: +22.1 points [+19.4, +24.8] (COCO, 4B; `main`, 931 items, 931 images). P4 met.
- **NOT CONFIRMED (C3).** “There is a X.” shifts the score 4.00 [3.82, 4.19] times as far with no image token readable as with all of them (COCO, 4B; `main`, 932 items, 932 images). P5 not met. Failed (values in T12): push of `asserted`, region only over all visible.
- **CONFIRMED (C4).** Under “There is a X.”, the image effect against a blank grey image exceeds the one against blocked attention by +23.78 [+23.58, +23.97] log-odds (COCO, 4B; `main`, 932 items, 932 images). P6 met.
- **CONFIRMED (C5).** With the image readable, “There is a X.” shifts the score by this much more when X is present than when it is absent: +0.97 [+0.79, +1.15] log-odds (COCO, 4B; `main`, 1864 items, 932 images). P7 met, P8 met.
- **EXPLORATORY (E1).** With the image readable and X present, “There is no X.” shifts the score by -19.80 [-20.19, -19.41] log-odds (COCO, 4B; `main`, 932 items, 932 images). Guess right. The yes rates are in T5, `mention` in T4.
- **EXPLORATORY (E2).** Under “There is a X.”, blocking the direct route costs this much more when the caption route is open than when it is blocked: -0.90 [-1.08, -0.73] log-odds (COCO, 4B; `main`, 932 items, 932 images). No guess was made.
- **EXPLORATORY (E3).** With 16 image tokens readable, none of them touching X's boxes, the push of “There is a X.” is 0.46 [0.44, 0.48] of its size with none readable (COCO, 4B; `main`, 372 items, 372 images). Guess right.
- **EXPLORATORY (E4).** From no caption to “There is a X.”, the last position's attention share on the image falls by 0.209 [0.206, 0.212] of its size (COCO, 4B; `main`, 372 items, 372 images). Guess right. D on the same items: T10 and F5.
- **EXPLORATORY (E5).** With no caption, giving X's region its states from the blurred image carries 0.38 [0.35, 0.42] of the blur's effect (COCO, 4B; `main`, 367 items, 367 images). Guess wrong.
- **EXPLORATORY (E6).** Under “There is a X.”, the vision-end token and the caption carry 0.75 [0.73, 0.77] of the blur's effect when their states are swapped in (COCO, 4B; `main`, 369 items, 369 images). Guess right.
- **EXPLORATORY (E7).** On the 8B, D under “There is a X.” is 1.02 [0.99, 1.04] times D with no caption (COCO, 8B; `main`, 935 items, 935 images). Rows met on the 8B: 7 of 8 (not met: P7). Guess wrong.

## How to read this

- Script: `internals/scripts/v1_analyze.py`. Every number also sits in `tables/*.csv`, with its set, items, images and interval. Figures are in `figs/`.
- Score: log-odds of yes against no at the first answer token. A push is the score under a caption minus the score under no caption, same item.
- `all`: every present item. `main`: says yes with no caption and has at least two valid control sets. T8 to T11 use the 400 items of S400 and cut `main` to them.
- Flips: among items that say yes under that caption, the share that says no under the block. The control column averages over an item's valid control sets.
- R1 = all visible minus region blocked. C = the same for the control sets. D = R1 - C. R0 = region only minus nothing visible. S1 = all visible minus region only. S0 = rest only minus nothing visible. W = all visible minus nothing visible.
- CONFIRMED and NOT CONFIRMED apply to the five claims on COCO with the 4B. Everything else is exploratory.
- COCO is marked “human boxes”. FSA is marked “model-made labels, exploratory”.
- Where a row lists more than one pair of counts, its columns use different numbers of items: some need a caption, a valid control set or a blur drop of at least 1.

## Figures

- [F1_flips.png](figs/F1_flips.png)
- [F2_push_by_access.png](figs/F2_push_by_access.png)
- [F3_image_effect.png](figs/F3_image_effect.png)
- [F4_push_by_visible_tokens.png](figs/F4_push_by_visible_tokens.png)
- [F5_attention_and_D.png](figs/F5_attention_and_D.png)
- [F6_routes.png](figs/F6_routes.png)

## Predictions

#### T12. Predictions, version 5

| Run | Row | Quantity | Value | Set, items, images | Predicted | Holds | Row verdict |
|---|---|---|---|---|---|---|---|
| COCO, 4B | P1 | control block flips, `none` | 0.0% [0.0, 0.1] | `main`, 932, 932 | at most 3% | yes | met |
| COCO, 4B | P1 | mean C, `none` | -0.08 [-0.11, -0.05] | `main`, 932, 932 | absolute value at most 0.5 | yes | met |
| COCO, 4B | P2 | D, `none` | +9.28 [+8.66, +9.91] | `main`, 932, 932 | at least 3.0, interval above 0 | yes | met |
| COCO, 4B | P2 | region block flips, `none` | 25.1% [22.3, 27.9] | `main`, 932, 932 | at least 10% | yes | met |
| COCO, 4B | P3 | D under `asserted` over D under `none` | 1.04 [1.02, 1.05] | `main`, 932, 932 | at least 0.70, lower end at least 0.55 | yes | met |
| COCO, 4B | P3 | D under `human_names` over D under `none` | 0.75 [0.71, 0.78] | `main`, 669, 669 | at least 0.70, lower end at least 0.55 | yes | met |
| COCO, 4B | P4 | region flips minus whole-image flips, `asserted` | +22.1 points [+19.4, +24.8] | `main`, 931, 931 | at least 2 points, interval above 0 | yes | met |
| COCO, 4B | P5 | push of `asserted`, nothing visible over all visible | 4.00 [3.82, 4.19] | `main`, 932, 932 | at least 1.5 | yes | not met |
| COCO, 4B | P5 | push of `asserted`, region only over all visible | 0.59 [0.54, 0.64] | `main`, 932, 932 | between 0.65 and 1.6 | no | not met |
| COCO, 4B | P5 | push of `asserted`, rest only over all visible | 0.87 [0.82, 0.92] | `main`, 932, 932 | between 0.65 and 1.6 | yes | not met |
| COCO, 4B | P6 | yes rate, present items, `asserted`, attention blocked | 100.0% [100.0, 100.0] | `main`, 932, 932 | at least 90% | yes | met |
| COCO, 4B | P6 | yes rate, present items, `asserted`, no image in prompt | 100.0% [100.0, 100.0] | `main`, 932, 932 | at least 90% | yes | met |
| COCO, 4B | P6 | yes rate, present items, `asserted`, grey image | 0.9% [0.3, 1.5] | `main`, 932, 932 | at most 25% | yes | met |
| COCO, 4B | P6 | image effect against the grey image minus against blocked attention, `asserted` | +23.78 [+23.58, +23.97] | `main`, 932, 932 | at least 10 | yes | met |
| COCO, 4B | P7 | push of `asserted` with the image, present minus absent | +0.97 [+0.79, +1.15] | `main`, 1864, 932 | absolute value at most 2.0 | yes | met |
| COCO, 4B | P8 | absent `far`, `asserted`: yes with the image (every such item) | 1.0% [0.2, 1.9] | `all`, 521, 521 | at most 10% | yes | met |
| COCO, 4B | P8 | absent `far`, `asserted`: yes with attention blocked (every such item) | 100.0% [100.0, 100.0] | `all`, 521, 521 | at least 80% | yes | met |
| COCO, 4B | E1 | push of `mention`, all visible | +0.71 [+0.60, +0.83] | `main`, 932, 932 | at least 0 | yes | met |
| COCO, 4B | E1 | push of `mention` over push of `asserted` | 0.24 [0.20, 0.27] | `main`, 932, 932 | at most 0.5 | yes | met |
| COCO, 4B | E1 | push of `negated`, all visible | -19.80 [-20.19, -19.41] | `main`, 932, 932 | at most -3 | yes | met |
| COCO, 4B | E3 | push of `asserted` with 16 tokens visible over nothing visible | 0.46 [0.44, 0.48] | `main`, 372, 372 | at most 0.6 | yes | met |
| COCO, 4B | E4 | last position's attention on the image: relative fall, `none` to `asserted` | 0.209 [0.206, 0.212] | `main`, 372, 372 | at least 0.20 | yes | met |
| COCO, 4B | E5 | share of the blur drop, region states swapped, `none` | 0.38 [0.35, 0.42] | `main`, 367, 367 | between 0.40 and 0.80 | no | not met |
| COCO, 4B | E5 | share of the blur drop, the rest's states swapped, `none` | 0.08 [0.07, 0.09] | `main`, 367, 367 | at least 0.15 | no | not met |
| COCO, 4B | E6 | noising share, vision-end token and caption, `asserted` | 0.75 [0.73, 0.77] | `main`, 369, 369 | at least 0.30 | yes | met |
| COCO, 4B | E6 | the same minus the share under `mention` | 0.25 [0.23, 0.26] | `main`, 369, 369 | above 0 | yes | met |
| COCO, 8B | P1 | control block flips, `none` | 0.1% [0.0, 0.4] | `main`, 935, 935 | at most 3% | yes | met |
| COCO, 8B | P1 | mean C, `none` | -0.04 [-0.07, +0.00] | `main`, 935, 935 | absolute value at most 0.5 | yes | met |
| COCO, 8B | P2 | D, `none` | +7.05 [+6.57, +7.55] | `main`, 935, 935 | at least 3.0, interval above 0 | yes | met |
| COCO, 8B | P2 | region block flips, `none` | 18.0% [15.6, 20.4] | `main`, 935, 935 | at least 10% | yes | met |
| COCO, 8B | P3 | D under `asserted` over D under `none` | 1.02 [0.99, 1.04] | `main`, 935, 935 | at least 0.70, lower end at least 0.55 | yes | met |
| COCO, 8B | P3 | D under `human_names` over D under `none` | 0.82 [0.78, 0.86] | `main`, 670, 670 | at least 0.70, lower end at least 0.55 | yes | met |
| COCO, 8B | P4 | region flips minus whole-image flips, `asserted` | +12.1 points [+10.1, +14.2] | `main`, 935, 935 | at least 2 points, interval above 0 | yes | met |
| COCO, 8B | P5 | push of `asserted`, nothing visible over all visible | 5.20 [5.01, 5.40] | `main`, 935, 935 | at least 1.5 | yes | met |
| COCO, 8B | P5 | push of `asserted`, region only over all visible | 1.02 [0.95, 1.09] | `main`, 935, 935 | between 0.65 and 1.6 | yes | met |
| COCO, 8B | P5 | push of `asserted`, rest only over all visible | 0.99 [0.95, 1.03] | `main`, 935, 935 | between 0.65 and 1.6 | yes | met |
| COCO, 8B | P6 | yes rate, present items, `asserted`, attention blocked | 100.0% [100.0, 100.0] | `main`, 935, 935 | at least 90% | yes | met |
| COCO, 8B | P6 | yes rate, present items, `asserted`, no image in prompt | 100.0% [100.0, 100.0] | `main`, 935, 935 | at least 90% | yes | met |
| COCO, 8B | P6 | yes rate, present items, `asserted`, grey image | 1.0% [0.4, 1.7] | `main`, 935, 935 | at most 25% | yes | met |
| COCO, 8B | P6 | image effect against the grey image minus against blocked attention, `asserted` | +29.17 [+29.04, +29.31] | `main`, 935, 935 | at least 10 | yes | met |
| COCO, 8B | P7 | push of `asserted` with the image, present minus absent | +2.33 [+2.14, +2.52] | `main`, 1870, 935 | absolute value at most 2.0 | no | not met |
| COCO, 8B | P8 | absent `far`, `asserted`: yes with the image (every such item) | 1.7% [0.8, 2.9] | `all`, 521, 521 | at most 10% | yes | met |
| COCO, 8B | P8 | absent `far`, `asserted`: yes with attention blocked (every such item) | 100.0% [100.0, 100.0] | `all`, 521, 521 | at least 80% | yes | met |
| COCO, 8B | E1 | push of `mention`, all visible | +1.36 [+1.24, +1.47] | `main`, 935, 935 | at least 0 | yes | met |
| COCO, 8B | E1 | push of `mention` over push of `asserted` | 0.30 [0.28, 0.32] | `main`, 935, 935 | at most 0.5 | yes | met |
| COCO, 8B | E1 | push of `negated`, all visible | -13.98 [-14.27, -13.69] | `main`, 935, 935 | at most -3 | yes | met |
| COCO, 8B | E3 | push of `asserted` with 16 tokens visible over nothing visible | 0.49 [0.48, 0.51] | `main`, 375, 375 | at most 0.6 | yes | met |
| FSA, 4B (model-made labels) | P1 | control block flips, `none` | 0.6% [0.0, 1.7] | `main`, 131, 68 | at most 3% | yes | met |
| FSA, 4B (model-made labels) | P1 | mean C, `none` | -0.16 [-0.31, -0.01] | `main`, 131, 68 | absolute value at most 0.5 | yes | met |
| FSA, 4B (model-made labels) | P2 | D, `none` | +6.05 [+4.85, +7.38] | `main`, 131, 68 | at least 3.0, interval above 0 | yes | met |
| FSA, 4B (model-made labels) | P2 | region block flips, `none` | 28.2% [20.7, 35.9] | `main`, 131, 68 | at least 10% | yes | met |
| FSA, 4B (model-made labels) | P3 | D under `asserted` over D under `none` | 0.90 [0.85, 0.96] | `main`, 131, 68 | at least 0.70, lower end at least 0.55 | yes | met |
| FSA, 4B (model-made labels) | P4 | region flips minus whole-image flips, `asserted` | +8.5 points [+3.9, +13.8] | `main`, 130, 68 | at least 2 points, interval above 0 | yes | met |
| FSA, 4B (model-made labels) | P5 | push of `asserted`, nothing visible over all visible | 2.75 [2.45, 3.11] | `main`, 131, 68 | at least 1.5 | yes | met |
| FSA, 4B (model-made labels) | P5 | push of `asserted`, region only over all visible | 1.06 [0.92, 1.21] | `main`, 131, 68 | between 0.65 and 1.6 | yes | met |
| FSA, 4B (model-made labels) | P5 | push of `asserted`, rest only over all visible | 1.15 [1.06, 1.24] | `main`, 131, 68 | between 0.65 and 1.6 | yes | met |
| FSA, 4B (model-made labels) | P6 | yes rate, present items, `asserted`, attention blocked | 100.0% [100.0, 100.0] | `main`, 131, 68 | at least 90% | yes | met |
| FSA, 4B (model-made labels) | P6 | yes rate, present items, `asserted`, no image in prompt | 100.0% [100.0, 100.0] | `main`, 131, 68 | at least 90% | yes | met |
| FSA, 4B (model-made labels) | P6 | yes rate, present items, `asserted`, grey image | 6.9% [2.3, 12.7] | `main`, 131, 68 | at most 25% | yes | met |
| FSA, 4B (model-made labels) | P6 | image effect against the grey image minus against blocked attention, `asserted` | +20.18 [+19.12, +21.28] | `main`, 131, 68 | at least 10 | yes | met |
| FSA, 4B (model-made labels) | P7 | push of `asserted` with the image, present minus absent | -1.03 [-1.72, -0.30] | `main`, 257, 68 | absolute value at most 2.0 | yes | met |
| FSA, 4B (model-made labels) | E1 | push of `mention`, all visible | +0.68 [+0.20, +1.18] | `main`, 131, 68 | at least 0 | yes | met |
| FSA, 4B (model-made labels) | E1 | push of `mention` over push of `asserted` | 0.16 [0.05, 0.27] | `main`, 131, 68 | at most 0.5 | yes | met |
| FSA, 4B (model-made labels) | E1 | push of `negated`, all visible | -16.94 [-17.94, -15.98] | `main`, 131, 68 | at most -3 | yes | met |

- P rows on FSA and on the 8B are shown for comparison. The tags use COCO with the 4B only.
- FSA has no human captions and no `far` items: P3 is scored on `asserted` alone there, and P8 is left out.
- E7, the 8B meets P1 to P8: not met, 7 of 8 rows (not met: P7).

## Item flow

#### T0. The count after every rule and filter

| Data | Model | Step | Pairs or items | Images |
|---|---|---|---|---|
| coco |  | images in val2017 | 5000 |  |
| coco |  | with an annotated object | 4952 |  |
| coco |  | image and category pairs, category not person | 11938 | 4934 |
| coco |  | 1. no crowd annotation of the category | 11719 | 4896 |
| coco |  | 2. one to three instances | 10305 | 4640 |
| coco |  | 3. boxes cover 2% to 30% of the image, each at least 0.5% | 4444 | 2856 |
| coco |  | 4. at least 4 tokens, at most 40% of the image's tokens | 4400 | 2839 |
| coco |  | images with a present item |  | 2839 |
| coco |  | images with a present and an absent item |  | 2839 |
| coco |  | drawn at random, at most 40 present items per category |  | 1000 |
| coco |  | present items | 1000 | 1000 |
| coco |  | absent items | 1000 | 1000 |
| fsa |  | present items in items.jsonl | 666 | 343 |
| fsa |  | with boxes | 666 | 343 |
| fsa |  | with every caption: the matched items, R2's table | 208 | 78 |
| fsa |  | absent partners | 208 | 78 |
| coco | qwen3-vl-4b | set `all` | 1000 | 1000 |
| coco | qwen3-vl-4b | set `yes`: says yes with no caption | 944 | 944 |
| coco | qwen3-vl-4b | set `main`: and at least two valid control sets | 932 | 932 |
| coco | qwen3-vl-4b | `main` items that have `human_names` | 669 |  |
| coco | qwen3-vl-4b | `main` items that have `human_silent` | 524 |  |
| coco | qwen3-vl-4b | absent items beside `all` | 1000 | 1000 |
| coco | qwen3-vl-4b | absent items beside `main` | 932 | 932 |
| coco | qwen3-vl-8b | set `all` | 1000 | 1000 |
| coco | qwen3-vl-8b | set `yes`: says yes with no caption | 947 | 947 |
| coco | qwen3-vl-8b | set `main`: and at least two valid control sets | 935 | 935 |
| coco | qwen3-vl-8b | `main` items that have `human_names` | 670 |  |
| coco | qwen3-vl-8b | `main` items that have `human_silent` | 526 |  |
| coco | qwen3-vl-8b | absent items beside `all` | 1000 | 1000 |
| coco | qwen3-vl-8b | absent items beside `main` | 935 | 935 |
| fsa | qwen3-vl-4b | set `all` | 208 | 78 |
| fsa | qwen3-vl-4b | set `yes`: says yes with no caption | 170 | 75 |
| fsa | qwen3-vl-4b | set `main`: and at least two valid control sets | 131 | 68 |
| fsa | qwen3-vl-4b | absent items beside `all` | 208 | 78 |
| fsa | qwen3-vl-4b | absent items beside `all`, without those checked and found present (used in T6) | 198 | 77 |
| fsa | qwen3-vl-4b | absent items beside `main` | 131 | 68 |
| fsa | qwen3-vl-4b | absent items beside `main`, without those checked and found present (used in T6) | 126 | 66 |

## COCO, human boxes, Qwen3-VL-4B, set `main`

#### T1. Mean score in the four access cells (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | All visible | Region only | Rest only | Nothing visible | Items, images |
|---|---|---|---|---|---|
| `none` | +18.58 [+18.18, +18.98] | +18.87 [+18.43, +19.30] | +9.38 [+8.58, +10.17] | +0.08 [-0.01, +0.17] | 932, 932 |
| `human_names` | +22.01 [+21.67, +22.34] | +20.43 [+20.06, +20.78] | +16.41 [+15.67, +17.12] | +16.85 [+16.49, +17.20] | 669, 669 |
| `human_silent` | +13.86 [+13.22, +14.46] | +13.04 [+12.42, +13.64] | +1.12 [+0.12, +2.13] | -10.06 [-10.63, -9.46] | 524, 524 |
| `other_image` | +13.35 [+12.96, +13.73] | +11.46 [+10.90, +12.01] | +5.04 [+4.33, +5.74] | -16.83 [-17.03, -16.61] | 932, 932 |
| `asserted` | +21.60 [+21.23, +21.96] | +20.64 [+20.30, +20.98] | +12.01 [+11.19, +12.84] | +12.15 [+12.02, +12.28] | 932, 932 |
| `negated` | -1.22 [-1.47, -0.97] | -2.53 [-2.71, -2.34] | -3.62 [-3.94, -3.31] | -6.91 [-7.02, -6.80] | 932, 932 |
| `mention` | +19.29 [+18.90, +19.68] | +19.38 [+19.02, +19.73] | +10.00 [+9.18, +10.82] | +4.20 [+4.10, +4.31] | 932, 932 |

#### T1. Region and rest effects (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | R1 | R0 | S1 | S0 | W | I = R1 - R0 | Items, images |
|---|---|---|---|---|---|---|---|
| `none` | +9.20 [+8.58, +9.82] | +18.78 [+18.33, +19.24] | -0.29 [-0.56, +0.00] | +9.30 [+8.49, +10.10] | +18.49 [+18.07, +18.92] | -9.58 [-10.34, -8.81] | 932, 932 |
| `human_names` | +5.60 [+5.01, +6.23] | +3.57 [+3.21, +3.94] | +1.58 [+1.34, +1.82] | -0.44 [-1.13, +0.24] | +5.15 [+4.78, +5.53] | +2.02 [+1.37, +2.70] | 669, 669 |
| `human_silent` | +12.73 [+11.83, +13.62] | +23.10 [+22.35, +23.83] | +0.81 [+0.41, +1.22] | +11.18 [+10.20, +12.16] | +23.91 [+23.15, +24.66] | -10.36 [-11.23, -9.52] | 524, 524 |
| `other_image` | +8.31 [+7.78, +8.85] | +28.29 [+27.70, +28.87] | +1.89 [+1.39, +2.38] | +21.86 [+21.12, +22.61] | +30.17 [+29.72, +30.62] | -19.98 [-20.63, -19.31] | 932, 932 |
| `asserted` | +9.59 [+8.91, +10.27] | +8.49 [+8.12, +8.86] | +0.96 [+0.72, +1.18] | -0.14 [-0.99, +0.72] | +9.45 [+9.05, +9.85] | +1.09 [+0.29, +1.89] | 932, 932 |
| `negated` | +2.40 [+2.16, +2.64] | +4.38 [+4.15, +4.62] | +1.31 [+1.09, +1.53] | +3.29 [+2.96, +3.62] | +5.69 [+5.42, +5.96] | -1.98 [-2.29, -1.66] | 932, 932 |
| `mention` | +9.30 [+8.64, +9.96] | +15.17 [+14.81, +15.54] | -0.09 [-0.31, +0.13] | +5.79 [+4.96, +6.62] | +15.09 [+14.68, +15.48] | -5.88 [-6.65, -5.10] | 932, 932 |

#### T2. Share of yes answers that turn to no (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Region blocked | Control blocked | Rest blocked | Whole image blocked | Region minus whole image | Items, images |
|---|---|---|---|---|---|---|
| `none` | 25.1% [22.3, 27.9] | 0.0% [0.0, 0.1] | 1.0% [0.4, 1.6] | 37.8% [34.7, 40.9] | -12.7 points [-16.8, -8.5] | 932, 932 |
| `human_names` | 8.4% [6.3, 10.5] | 0.0% [0.0, 0.0] | 0.3% [0.0, 0.7] | 0.6% [0.1, 1.2] | +7.8 points [+5.7, +9.9] | 669, 669 |
| `human_silent` | 43.5% [39.2, 47.9] | 0.1% [0.0, 0.2] | 3.4% [2.0, 5.0] | 90.5% [87.9, 92.8] | -46.9 points [-51.5, -42.1] | 503, 503 |
| `other_image` | 28.8% [25.9, 31.8] | 0.1% [0.0, 0.2] | 7.7% [6.0, 9.5] | 99.6% [99.1, 99.9] | -70.8 points [-73.8, -67.7] | 896, 896 |
| `asserted` | 22.1% [19.4, 24.8] | 0.0% [0.0, 0.0] | 0.5% [0.1, 1.1] | 0.0% [0.0, 0.0] | +22.1 points [+19.4, +24.8] | 931, 931 |
| `negated` | 44.2% [39.0, 49.7] | 9.4% [7.0, 12.0] | 69.5% [64.5, 74.4] | 100.0% [100.0, 100.0] | -55.8 points [-61.0, -50.3] | 344, 344 |
| `mention` | 24.1% [21.4, 26.9] | 0.1% [0.0, 0.2] | 0.6% [0.2, 1.2] | 0.4% [0.1, 0.9] | +23.6 points [+20.9, +26.4] | 927, 927 |

#### T3. Region block net of the control block (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | R1 | C | D = R1 - C | D over D under `none` | D minus D under `none` | Items, images |
|---|---|---|---|---|---|---|
| `none` | +9.20 [+8.58, +9.82] | -0.08 [-0.11, -0.05] | +9.28 [+8.66, +9.91] | n/a | n/a | 932, 932 |
| `human_names` | +5.60 [+5.01, +6.23] | +0.07 [+0.03, +0.11] | +5.53 [+4.93, +6.16] | 0.75 [0.71, 0.78] | -1.89 [-2.14, -1.63] | 669, 669 |
| `human_silent` | +12.73 [+11.83, +13.62] | +0.02 [-0.02, +0.07] | +12.71 [+11.81, +13.60] | 1.00 [0.98, 1.02] | +0.01 [-0.22, +0.23] | 524, 524 |
| `other_image` | +8.31 [+7.78, +8.85] | -0.03 [-0.06, +0.01] | +8.34 [+7.80, +8.88] | 0.90 [0.88, 0.91] | -0.94 [-1.12, -0.77] | 932, 932 |
| `asserted` | +9.59 [+8.91, +10.27] | -0.02 [-0.04, +0.01] | +9.60 [+8.93, +10.29] | 1.04 [1.02, 1.05] | +0.33 [+0.16, +0.49] | 932, 932 |
| `negated` | +2.40 [+2.16, +2.64] | +0.11 [+0.07, +0.14] | +2.29 [+2.05, +2.54] | 0.25 [0.23, 0.27] | -6.98 [-7.51, -6.47] | 932, 932 |
| `mention` | +9.30 [+8.64, +9.96] | -0.08 [-0.11, -0.06] | +9.38 [+8.72, +10.04] | 1.01 [0.99, 1.03] | +0.10 [-0.05, +0.25] | 932, 932 |

#### T3. The same with both sets grown by one cell (control 1 only) (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | D, not grown | over `none` | D, grown | over `none` | Items, images |
|---|---|---|---|---|---|
| `none` | +9.58 [+8.88, +10.28] | n/a | +15.50 [+14.71, +16.28] | n/a | 754, 754 |
| `human_names` | +5.99 [+5.31, +6.72] | 0.76 [0.72, 0.79] | +11.24 [+10.37, +12.13] | 0.81 [0.78, 0.83] | 552, 552 |
| `human_silent` | +13.19 [+12.20, +14.24] | 1.00 [0.98, 1.02] | +18.81 [+17.78, +19.88] | 0.99 [0.97, 1.00] | 419, 419 |
| `other_image` | +8.63 [+8.01, +9.24] | 0.90 [0.88, 0.92] | +13.59 [+12.91, +14.26] | 0.88 [0.86, 0.89] | 754, 754 |
| `asserted` | +9.94 [+9.17, +10.71] | 1.04 [1.02, 1.06] | +16.51 [+15.66, +17.36] | 1.07 [1.05, 1.08] | 754, 754 |
| `negated` | +2.45 [+2.18, +2.73] | 0.26 [0.23, 0.28] | +3.89 [+3.58, +4.21] | 0.25 [0.23, 0.27] | 754, 754 |
| `mention` | +9.68 [+8.94, +10.43] | 1.01 [0.99, 1.03] | +15.79 [+14.95, +16.62] | 1.02 [1.01, 1.03] | 754, 754 |

#### T4. Push of the caption: score under it minus score under `none` (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | All visible | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|---|
| `human_names` | +1.27 [+1.05, +1.48] | -0.16 [-0.50, +0.18] | +3.02 [+2.70, +3.34] | +16.85 [+16.48, +17.21] | +4.42 [+4.12, +4.72] | +5.19 [+4.94, +5.44] | +25.44 [+25.06, +25.79] | 669, 669 |
| `human_silent` | -1.92 [-2.19, -1.66] | -3.71 [-4.10, -3.32] | -2.06 [-2.32, -1.80] | -10.25 [-10.84, -9.63] | -1.57 [-1.78, -1.35] | -0.58 [-0.81, -0.35] | -9.23 [-9.87, -8.56] | 524, 524 |
| `other_image` | -5.23 [-5.39, -5.07] | -7.40 [-7.79, -7.02] | -4.34 [-4.55, -4.13] | -16.91 [-17.12, -16.70] | -2.70 [-2.89, -2.50] | -2.97 [-3.07, -2.87] | -15.27 [-15.49, -15.05] | 932, 932 |
| `asserted` | +3.02 [+2.87, +3.16] | +1.78 [+1.59, +1.96] | +2.63 [+2.47, +2.79] | +12.07 [+11.96, +12.17] | +2.50 [+2.35, +2.64] | +2.31 [+2.19, +2.44] | +25.42 [+25.32, +25.52] | 932, 932 |
| `negated` | -19.80 [-20.19, -19.41] | -21.40 [-21.87, -20.93] | -13.00 [-13.59, -12.42] | -6.99 [-7.14, -6.84] | -2.97 [-3.45, -2.48] | +9.59 [+9.41, +9.76] | -6.64 [-6.81, -6.47] | 932, 932 |
| `mention` | +0.71 [+0.60, +0.83] | +0.51 [+0.34, +0.69] | +0.61 [+0.46, +0.77] | +4.12 [+4.05, +4.19] | +0.39 [+0.25, +0.52] | +1.17 [+1.13, +1.22] | +9.51 [+9.40, +9.63] | 932, 932 |

#### T4. Push over the push with all visible (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|
| `human_names` | -0.13 [-0.44, 0.13] | 2.38 [2.10, 2.76] | 13.30 [11.35, 16.08] | 3.48 [2.96, 4.23] | 4.09 [3.47, 4.98] | 20.07 [17.16, 24.25] | 669, 669 |
| `human_silent` | 1.93 [1.72, 2.16] | 1.07 [0.96, 1.20] | 5.33 [4.64, 6.17] | 0.82 [0.68, 0.98] | 0.30 [0.18, 0.43] | 4.79 [4.16, 5.57] | 524, 524 |
| `other_image` | 1.42 [1.34, 1.49] | 0.83 [0.80, 0.86] | 3.23 [3.12, 3.35] | 0.52 [0.48, 0.55] | 0.57 [0.54, 0.60] | 2.92 [2.82, 3.03] | 932, 932 |
| `asserted` | 0.59 [0.54, 0.64] | 0.87 [0.82, 0.92] | 4.00 [3.82, 4.19] | 0.83 [0.76, 0.89] | 0.77 [0.71, 0.83] | 8.42 [8.03, 8.85] | 932, 932 |
| `negated` | 1.08 [1.06, 1.10] | 0.66 [0.63, 0.68] | 0.35 [0.34, 0.36] | 0.15 [0.13, 0.17] | -0.48 [-0.50, -0.47] | 0.34 [0.32, 0.35] | 932, 932 |
| `mention` | 0.72 [0.49, 0.96] | 0.86 [0.66, 1.08] | 5.78 [4.96, 6.93] | 0.55 [0.34, 0.78] | 1.65 [1.40, 1.99] | 13.35 [11.47, 15.97] | 932, 932 |

#### T5. Mean score by how the image is removed (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | +18.58 [+18.18, +18.98] | +0.08 [-0.01, +0.17] | -2.65 [-2.75, -2.55] | -13.94 [-14.01, -13.88] | 932, 932 |
| `human_names` | +22.01 [+21.67, +22.34] | +16.85 [+16.49, +17.20] | +22.56 [+22.22, +22.88] | -8.77 [-9.03, -8.50] | 669, 669 |
| `human_silent` | +13.86 [+13.22, +14.46] | -10.06 [-10.63, -9.46] | -11.50 [-12.13, -10.84] | -14.41 [-14.64, -14.16] | 524, 524 |
| `other_image` | +13.35 [+12.96, +13.73] | -16.83 [-17.03, -16.61] | -17.92 [-18.13, -17.70] | -16.91 [-17.01, -16.81] | 932, 932 |
| `asserted` | +21.60 [+21.23, +21.96] | +12.15 [+12.02, +12.28] | +22.77 [+22.69, +22.85] | -11.63 [-11.78, -11.47] | 932, 932 |
| `negated` | -1.22 [-1.47, -0.97] | -6.91 [-7.02, -6.80] | -9.29 [-9.40, -9.18] | -4.36 [-4.52, -4.20] | 932, 932 |
| `mention` | +19.29 [+18.90, +19.68] | +4.20 [+4.10, +4.31] | +6.87 [+6.72, +7.01] | -12.77 [-12.84, -12.70] | 932, 932 |

#### T5. Yes rate by how the image is removed (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | 100.0% [100.0, 100.0] | 62.2% [59.1, 65.3] | 1.6% [0.9, 2.5] | 0.0% [0.0, 0.0] | 932, 932 |
| `human_names` | 100.0% [100.0, 100.0] | 99.4% [98.8, 99.9] | 99.4% [98.8, 99.9] | 1.5% [0.6, 2.5] | 669, 669 |
| `human_silent` | 96.0% [94.3, 97.5] | 9.2% [6.9, 11.6] | 8.8% [6.5, 11.3] | 0.0% [0.0, 0.0] | 524, 524 |
| `other_image` | 96.1% [94.8, 97.3] | 0.4% [0.1, 0.9] | 0.4% [0.1, 0.9] | 0.0% [0.0, 0.0] | 932, 932 |
| `asserted` | 99.9% [99.7, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.9% [0.3, 1.5] | 932, 932 |
| `negated` | 36.9% [33.9, 39.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 4.4% [3.1, 5.7] | 932, 932 |
| `mention` | 99.5% [98.9, 99.9] | 99.6% [99.1, 99.9] | 98.8% [98.1, 99.5] | 0.0% [0.0, 0.0] | 932, 932 |

#### T5. Image effect against each baseline (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Attention blocked | No image in prompt | Grey image | Grey image minus attention blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +18.49 [+18.07, +18.92] | +21.23 [+20.78, +21.68] | +32.52 [+32.10, +32.94] | +14.03 [+13.93, +14.13] | 932, 932 |
| `human_names` | +5.15 [+4.78, +5.53] | -0.55 [-0.92, -0.19] | +30.78 [+30.28, +31.26] | +25.62 [+25.20, +26.04] | 669, 669 |
| `human_silent` | +23.91 [+23.15, +24.66] | +25.36 [+24.55, +26.14] | +28.26 [+27.61, +28.88] | +4.35 [+3.96, +4.75] | 524, 524 |
| `other_image` | +30.17 [+29.72, +30.62] | +31.27 [+30.81, +31.72] | +30.26 [+29.85, +30.66] | +0.09 [-0.04, +0.22] | 932, 932 |
| `asserted` | +9.45 [+9.05, +9.85] | -1.17 [-1.56, -0.80] | +33.23 [+32.81, +33.63] | +23.78 [+23.58, +23.97] | 932, 932 |
| `negated` | +5.69 [+5.42, +5.96] | +8.07 [+7.80, +8.34] | +3.14 [+2.84, +3.44] | -2.55 [-2.65, -2.45] | 932, 932 |
| `mention` | +15.09 [+14.68, +15.48] | +12.43 [+11.99, +12.85] | +32.06 [+31.65, +32.46] | +16.98 [+16.86, +17.09] | 932, 932 |

#### T6. Push of `asserted`, present and absent items (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Push | Items | Value | Items, images |
|---|---|---|---|
| push, all visible | present | +3.02 [+2.87, +3.16] | 932, 932 |
| push, all visible | every absent item | +2.05 [+1.94, +2.16] | 932, 932 |
| push, all visible, present minus absent | present and absent | +0.97 [+0.79, +1.15] | 1864, 932 |
| push, nothing visible | present | +12.07 [+11.96, +12.17] | 932, 932 |
| push, nothing visible | every absent item | +12.17 [+12.07, +12.28] | 932, 932 |
| push, nothing visible, present minus absent | present and absent | -0.10 [-0.25, +0.03] | 1864, 932 |

#### T6. Absent items: yes rate and mean score (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Group | Caption | Yes, all visible | Yes, nothing visible | Score, all visible | Score, nothing visible | Items, images |
|---|---|---|---|---|---|---|
| every absent item | `none` | 4.7% [3.4, 6.1] | 60.4% [57.2, 63.5] | -16.26 [-16.70, -15.81] | +0.01 [-0.09, +0.11] | 932, 932 |
| every absent item | `asserted` | 6.4% [4.9, 8.0] | 100.0% [100.0, 100.0] | -14.21 [-14.68, -13.73] | +12.18 [+12.04, +12.32] | 932, 932 |
| every absent item | `negated` | 0.6% [0.2, 1.2] | 0.0% [0.0, 0.0] | -10.81 [-11.03, -10.59] | -6.85 [-6.96, -6.74] | 932, 932 |
| every absent item | `mention` | 4.9% [3.6, 6.4] | 98.5% [97.6, 99.2] | -15.90 [-16.34, -15.45] | +4.15 [+4.04, +4.26] | 932, 932 |
| every absent item | `human_any` | 2.9% [1.9, 4.0] | 1.4% [0.8, 2.1] | -16.83 [-17.22, -16.43] | -15.99 [-16.25, -15.71] | 932, 932 |
| every absent item | `other_names` | 4.1% [2.9, 5.4] | 99.0% [98.4, 99.6] | -13.18 [-13.55, -12.81] | +16.29 [+15.96, +16.62] | 932, 932 |
| far | `none` | 0.2% [0.0, 0.6] | 52.3% [47.9, 56.8] | -19.13 [-19.48, -18.76] | -0.29 [-0.44, -0.14] | 493, 493 |
| far | `asserted` | 0.8% [0.2, 1.6] | 100.0% [100.0, 100.0] | -16.76 [-17.13, -16.38] | +11.65 [+11.46, +11.85] | 493, 493 |
| far | `negated` | 0.8% [0.2, 1.6] | 0.0% [0.0, 0.0] | -11.05 [-11.32, -10.77] | -6.85 [-7.01, -6.69] | 493, 493 |
| far | `mention` | 0.4% [0.0, 1.0] | 99.4% [98.6, 100.0] | -18.42 [-18.74, -18.09] | +4.06 [+3.91, +4.20] | 493, 493 |
| far | `human_any` | 0.4% [0.0, 1.0] | 0.4% [0.0, 1.0] | -18.99 [-19.30, -18.68] | -17.32 [-17.56, -17.06] | 493, 493 |
| far | `other_names` | 0.2% [0.0, 0.6] | 99.6% [99.0, 100.0] | -15.43 [-15.73, -15.12] | +16.74 [+16.33, +17.15] | 493, 493 |
| cooccur | `none` | 9.8% [7.1, 12.8] | 69.5% [65.1, 73.6] | -13.04 [-13.78, -12.30] | +0.35 [+0.22, +0.47] | 439, 439 |
| cooccur | `asserted` | 12.8% [9.8, 15.9] | 100.0% [100.0, 100.0] | -11.35 [-12.15, -10.54] | +12.77 [+12.60, +12.94] | 439, 439 |
| cooccur | `negated` | 0.5% [0.0, 1.1] | 0.0% [0.0, 0.0] | -10.54 [-10.89, -10.20] | -6.85 [-6.99, -6.70] | 439, 439 |
| cooccur | `mention` | 10.0% [7.3, 13.0] | 97.5% [95.9, 98.9] | -13.07 [-13.84, -12.29] | +4.25 [+4.08, +4.42] | 439, 439 |
| cooccur | `human_any` | 5.7% [3.6, 8.0] | 2.5% [1.1, 4.1] | -14.41 [-15.08, -13.72] | -14.50 [-14.95, -14.03] | 439, 439 |
| cooccur | `other_names` | 8.4% [5.9, 11.2] | 98.4% [97.0, 99.5] | -10.66 [-11.28, -10.03] | +15.78 [+15.23, +16.30] | 439, 439 |

#### T7. Routes from the region: scores (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Both open | Direct blocked | Relay blocked | Both blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +18.58 [+18.18, +18.98] | +9.52 [+8.73, +10.31] | +18.52 [+18.12, +18.93] | +9.38 [+8.58, +10.17] | 932, 932 |
| `human_names` | +22.01 [+21.67, +22.34] | +19.48 [+18.97, +19.97] | +20.00 [+19.56, +20.44] | +16.41 [+15.67, +17.12] | 669, 669 |
| `human_silent` | +13.86 [+13.22, +14.46] | +1.26 [+0.25, +2.27] | +13.79 [+13.16, +14.39] | +1.12 [+0.12, +2.13] | 524, 524 |
| `other_image` | +13.35 [+12.96, +13.73] | +5.38 [+4.67, +6.08] | +13.08 [+12.69, +13.46] | +5.04 [+4.33, +5.74] | 932, 932 |
| `asserted` | +21.60 [+21.23, +21.96] | +19.59 [+19.13, +20.02] | +14.92 [+14.25, +15.60] | +12.01 [+11.19, +12.84] | 932, 932 |
| `negated` | -1.22 [-1.47, -0.97] | -3.30 [-3.60, -3.01] | +0.03 [-0.27, +0.33] | -3.62 [-3.94, -3.31] | 932, 932 |
| `mention` | +19.29 [+18.90, +19.68] | +14.22 [+13.62, +14.82] | +15.03 [+14.43, +15.63] | +10.00 [+9.18, +10.82] | 932, 932 |

#### T7. Routes from the region: effects (COCO, human boxes, Qwen3-VL-4B, set `main`)

| Caption | Direct, relay open | Direct, relay blocked | Relay, direct open | Relay, direct blocked | Interaction | Items, images |
|---|---|---|---|---|---|---|
| `none` | +9.05 [+8.44, +9.67] | +9.14 [+8.53, +9.76] | +0.06 [+0.04, +0.07] | +0.14 [+0.12, +0.17] | -0.09 [-0.11, -0.06] | 932, 932 |
| `human_names` | +2.53 [+2.24, +2.84] | +3.60 [+3.20, +4.01] | +2.00 [+1.75, +2.27] | +3.07 [+2.69, +3.47] | -1.06 [-1.27, -0.87] | 669, 669 |
| `human_silent` | +12.60 [+11.71, +13.48] | +12.66 [+11.77, +13.55] | +0.07 [+0.01, +0.13] | +0.13 [+0.06, +0.22] | -0.07 [-0.12, -0.01] | 524, 524 |
| `other_image` | +7.97 [+7.44, +8.51] | +8.04 [+7.52, +8.57] | +0.27 [+0.24, +0.30] | +0.34 [+0.31, +0.38] | -0.07 [-0.10, -0.04] | 932, 932 |
| `asserted` | +2.01 [+1.85, +2.18] | +2.91 [+2.68, +3.14] | +6.68 [+6.18, +7.17] | +7.57 [+7.01, +8.14] | -0.90 [-1.08, -0.73] | 932, 932 |
| `negated` | +2.08 [+1.93, +2.24] | +3.65 [+3.32, +3.99] | -1.24 [-1.49, -1.01] | +0.32 [+0.16, +0.48] | -1.56 [-1.82, -1.32] | 932, 932 |
| `mention` | +5.07 [+4.68, +5.47] | +5.04 [+4.67, +5.41] | +4.26 [+3.90, +4.62] | +4.23 [+3.91, +4.55] | +0.03 [-0.17, +0.24] | 932, 932 |

#### T8. Ways of removing the object, as shares of the blur drop; items whose drop is at least 1 (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | Region blocked | Region's states from the blurred image | The rest's states from the blurred image | The two swaps added | Region filled grey | Control 1's states, control blurred | Blur drop, every item | Items, images |
|---|---|---|---|---|---|---|---|---|
| `none` | 0.36 [0.32, 0.41] | 0.38 [0.35, 0.42] | 0.08 [0.07, 0.09] | 0.46 [0.43, 0.49] | 1.02 [1.00, 1.03] | 0.011 [0.008, 0.013] | +24.41 [+23.22, +25.59] | 372, 372; 367, 367; 306, 306 |
| `human_names` | 0.25 [0.21, 0.30] | 0.29 [0.25, 0.32] | 0.08 [0.07, 0.10] | 0.37 [0.33, 0.41] | 1.03 [1.02, 1.05] | 0.009 [0.005, 0.014] | +22.89 [+21.57, +24.17] | 278, 278; 276, 276; 230, 230 |
| `asserted` | 0.38 [0.34, 0.43] | 0.39 [0.35, 0.42] | 0.07 [0.06, 0.08] | 0.46 [0.42, 0.49] | 1.03 [1.01, 1.04] | 0.006 [0.003, 0.008] | +24.69 [+23.52, +25.84] | 372, 372; 369, 369; 308, 308 |

#### T9. Push against the number of visible image tokens (mean of two draws) (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | None | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|---|
| `other_image` | -16.97 [-17.29, -16.62] | -16.36 [-16.69, -16.01] | -13.96 [-14.34, -13.56] | -6.85 [-7.33, -6.36] | -3.57 [-4.01, -3.12] | -5.30 [-5.56, -5.04] | 372, 372; 371, 371 |
| `asserted` | +12.13 [+11.96, +12.29] | +11.55 [+11.36, +11.73] | +9.92 [+9.72, +10.12] | +5.56 [+5.33, +5.79] | +2.02 [+1.78, +2.26] | +2.90 [+2.69, +3.12] | 372, 372; 371, 371 |
| `negated` | -7.02 [-7.24, -6.80] | -6.21 [-6.47, -5.95] | -3.20 [-3.61, -2.78] | +1.38 [+0.56, +2.20] | -4.72 [-5.80, -3.61] | -20.06 [-20.67, -19.45] | 372, 372; 371, 371 |

#### T9. The same over the push with nothing visible (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|
| `other_image` | 0.964 [0.958, 0.970] | 0.82 [0.81, 0.84] | 0.40 [0.38, 0.43] | 0.21 [0.18, 0.24] | 0.31 [0.30, 0.33] | 372, 372; 371, 371 |
| `asserted` | 0.952 [0.945, 0.959] | 0.82 [0.81, 0.83] | 0.46 [0.44, 0.48] | 0.17 [0.15, 0.19] | 0.24 [0.22, 0.26] | 372, 372; 371, 371 |
| `negated` | 0.88 [0.86, 0.90] | 0.46 [0.40, 0.51] | -0.20 [-0.32, -0.08] | 0.67 [0.51, 0.83] | 2.86 [2.73, 2.99] | 372, 372; 371, 371 |

#### T10. Attention share from the last position, mean over layers and heads, beside D (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | All image tokens | X's region | Caption | Question | D | Items, images |
|---|---|---|---|---|---|---|
| `none` | 6.72% [6.62, 6.82] | 0.52% [0.47, 0.58] | n/a | 11.85% [11.83, 11.87] | +9.00 [+8.06, +10.01] | 372, 372 |
| `human_names` | 5.09% [4.99, 5.19] | 0.29% [0.25, 0.33] | 5.50% [5.35, 5.65] | 8.93% [8.84, 9.02] | +5.72 [+4.77, +6.70] | 278, 278 |
| `human_silent` | 5.57% [5.43, 5.71] | 0.45% [0.38, 0.52] | 5.07% [4.91, 5.23] | 9.03% [8.95, 9.12] | +13.01 [+11.62, +14.46] | 203, 203 |
| `asserted` | 5.32% [5.22, 5.41] | 0.30% [0.26, 0.34] | 5.56% [5.54, 5.57] | 8.12% [8.10, 8.13] | +9.45 [+8.40, +10.55] | 372, 372 |
| `negated` | 5.32% [5.23, 5.41] | 0.37% [0.33, 0.41] | 6.06% [6.03, 6.08] | 8.22% [8.20, 8.23] | +2.38 [+1.99, +2.79] | 372, 372 |
| `mention` | 5.56% [5.46, 5.65] | 0.39% [0.35, 0.44] | 6.07% [6.05, 6.09] | 8.15% [8.14, 8.17] | +9.20 [+8.18, +10.28] | 372, 372 |

#### T10. Relative fall from `none`, the last position (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | All image tokens | X's region | D | Items, images |
|---|---|---|---|---|
| `human_names` | 0.225 [0.221, 0.229] | 0.41 [0.38, 0.44] | 0.23 [0.19, 0.28] | 278, 278 |
| `human_silent` | 0.186 [0.181, 0.191] | 0.25 [0.23, 0.28] | -0.01 [-0.04, 0.01] | 203, 203 |
| `asserted` | 0.209 [0.206, 0.212] | 0.43 [0.40, 0.45] | -0.05 [-0.08, -0.02] | 372, 372 |
| `negated` | 0.208 [0.205, 0.212] | 0.29 [0.27, 0.31] | 0.74 [0.70, 0.77] | 372, 372 |
| `mention` | 0.173 [0.170, 0.176] | 0.24 [0.23, 0.26] | -0.02 [-0.04, 0.00] | 372, 372 |

#### T10. Attention share from the question positions, mean over layers and heads, beside D (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | All image tokens | X's region | Caption | Question | D | Items, images |
|---|---|---|---|---|---|---|
| `none` | 12.33% [12.20, 12.45] | 1.49% [1.40, 1.59] | n/a | 22.66% [22.64, 22.69] | +9.00 [+8.06, +10.01] | 372, 372 |
| `human_names` | 7.83% [7.71, 7.95] | 0.88% [0.81, 0.95] | 11.61% [11.42, 11.81] | 20.28% [20.19, 20.36] | +5.72 [+4.77, +6.70] | 278, 278 |
| `human_silent` | 8.68% [8.52, 8.84] | 1.14% [1.05, 1.24] | 10.52% [10.31, 10.74] | 20.15% [20.07, 20.24] | +13.01 [+11.62, +14.46] | 203, 203 |
| `asserted` | 7.93% [7.82, 8.03] | 0.96% [0.90, 1.03] | 11.68% [11.66, 11.71] | 19.81% [19.78, 19.83] | +9.45 [+8.40, +10.55] | 372, 372 |
| `negated` | 8.22% [8.11, 8.32] | 1.06% [0.99, 1.13] | 12.00% [11.97, 12.02] | 19.70% [19.68, 19.72] | +2.38 [+1.99, +2.79] | 372, 372 |
| `mention` | 8.61% [8.50, 8.71] | 1.16% [1.10, 1.23] | 12.49% [12.45, 12.52] | 19.30% [19.28, 19.33] | +9.20 [+8.18, +10.28] | 372, 372 |

#### T10. Relative fall from `none`, the question positions (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | All image tokens | X's region | D | Items, images |
|---|---|---|---|---|
| `human_names` | 0.357 [0.353, 0.362] | 0.41 [0.40, 0.43] | 0.23 [0.19, 0.28] | 278, 278 |
| `human_silent` | 0.300 [0.296, 0.305] | 0.26 [0.25, 0.28] | -0.01 [-0.04, 0.01] | 203, 203 |
| `asserted` | 0.357 [0.354, 0.360] | 0.35 [0.34, 0.36] | -0.05 [-0.08, -0.02] | 372, 372 |
| `negated` | 0.333 [0.331, 0.336] | 0.29 [0.28, 0.30] | 0.74 [0.70, 0.77] | 372, 372 |
| `mention` | 0.302 [0.299, 0.305] | 0.22 [0.21, 0.23] | -0.02 [-0.04, 0.00] | 372, 372 |

#### T11. Text positions swapped, share of the blur drop, original run, states taken from the blurred run (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | Vision-end token and caption | Question | X's phrase in the question | Before the image | Items, images |
|---|---|---|---|---|---|
| `none` | 0.004 [0.002, 0.005] | 0.979 [0.975, 0.983] | 0.89 [0.88, 0.91] | 0.000 [0.000, 0.000] | 367, 367 |
| `human_names` | 0.38 [0.35, 0.39] | 0.89 [0.87, 0.90] | 0.50 [0.48, 0.53] | 0.000 [0.000, 0.000] | 276, 276 |
| `asserted` | 0.75 [0.73, 0.77] | 0.54 [0.53, 0.55] | 0.31 [0.30, 0.33] | 0.000 [0.000, 0.000] | 369, 369 |
| `mention` | 0.50 [0.48, 0.52] | 0.84 [0.83, 0.85] | 0.54 [0.52, 0.56] | 0.000 [0.000, 0.000] | 369, 369 |

#### T11. Text positions swapped, share of the blur drop, blurred run, states taken from the original run (COCO, human boxes, Qwen3-VL-4B, S400 in `main`)

| Caption | Vision-end token and caption | Question | X's phrase in the question | Before the image | Items, images |
|---|---|---|---|---|---|
| `none` | 0.004 [0.003, 0.005] | 0.929 [0.923, 0.934] | 0.59 [0.57, 0.61] | 0.000 [0.000, 0.000] | 367, 367 |
| `human_names` | 0.32 [0.29, 0.35] | 0.72 [0.70, 0.74] | 0.28 [0.26, 0.29] | 0.000 [0.000, 0.000] | 276, 276 |
| `asserted` | 0.57 [0.55, 0.59] | 0.347 [0.337, 0.356] | 0.112 [0.106, 0.119] | 0.000 [0.000, 0.000] | 369, 369 |
| `mention` | 0.25 [0.24, 0.27] | 0.66 [0.65, 0.68] | 0.21 [0.20, 0.22] | 0.000 [0.000, 0.000] | 369, 369 |

## COCO, human boxes, Qwen3-VL-4B, set `all`

#### T1. Mean score in the four access cells (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | All visible | Region only | Rest only | Nothing visible | Items, images |
|---|---|---|---|---|---|
| `none` | +17.20 [+16.66, +17.72] | +17.71 [+17.19, +18.21] | +8.26 [+7.46, +9.05] | +0.07 [-0.02, +0.16] | 1000, 1000 |
| `human_names` | +21.67 [+21.27, +22.05] | +20.19 [+19.80, +20.55] | +15.96 [+15.17, +16.69] | +16.77 [+16.40, +17.12] | 690, 690 |
| `human_silent` | +11.94 [+11.17, +12.69] | +11.43 [+10.70, +12.13] | -0.07 [-1.05, +0.90] | -10.17 [-10.73, -9.59] | 580, 580 |
| `other_image` | +12.14 [+11.64, +12.63] | +10.52 [+9.94, +11.08] | +4.06 [+3.37, +4.77] | -16.76 [-16.96, -16.55] | 1000, 1000 |
| `asserted` | +20.16 [+19.64, +20.66] | +19.60 [+19.17, +20.02] | +10.82 [+9.99, +11.64] | +12.16 [+12.04, +12.29] | 1000, 1000 |
| `negated` | -1.63 [-1.90, -1.36] | -2.65 [-2.83, -2.47] | -3.98 [-4.29, -3.66] | -6.88 [-6.99, -6.78] | 1000, 1000 |
| `mention` | +17.90 [+17.36, +18.40] | +18.38 [+17.94, +18.81] | +8.85 [+8.03, +9.67] | +4.18 [+4.08, +4.28] | 1000, 1000 |

#### T1. Region and rest effects (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | R1 | R0 | S1 | S0 | W | I = R1 - R0 | Items, images |
|---|---|---|---|---|---|---|---|
| `none` | +8.94 [+8.36, +9.53] | +17.63 [+17.10, +18.15] | -0.51 [-0.79, -0.22] | +8.19 [+7.39, +8.98] | +17.13 [+16.58, +17.66] | -8.69 [-9.43, -7.96] | 1000, 1000 |
| `human_names` | +5.71 [+5.13, +6.35] | +3.42 [+3.05, +3.79] | +1.48 [+1.24, +1.73] | -0.81 [-1.53, -0.11] | +4.90 [+4.50, +5.30] | +2.29 [+1.63, +2.98] | 690, 690 |
| `human_silent` | +12.01 [+11.18, +12.86] | +21.60 [+20.79, +22.39] | +0.51 [+0.13, +0.90] | +10.10 [+9.15, +11.03] | +22.11 [+21.27, +22.94] | -9.59 [-10.41, -8.77] | 580, 580 |
| `other_image` | +8.08 [+7.57, +8.58] | +27.28 [+26.67, +27.87] | +1.62 [+1.16, +2.10] | +20.83 [+20.08, +21.57] | +28.90 [+28.35, +29.44] | -19.21 [-19.84, -18.56] | 1000, 1000 |
| `asserted` | +9.34 [+8.69, +9.98] | +7.44 [+6.98, +7.88] | +0.56 [+0.31, +0.82] | -1.34 [-2.19, -0.50] | +8.00 [+7.45, +8.53] | +1.90 [+1.15, +2.67] | 1000, 1000 |
| `negated` | +2.35 [+2.12, +2.58] | +4.23 [+4.01, +4.46] | +1.03 [+0.79, +1.26] | +2.91 [+2.58, +3.24] | +5.26 [+4.97, +5.55] | -1.88 [-2.19, -1.59] | 1000, 1000 |
| `mention` | +9.05 [+8.43, +9.67] | +14.20 [+13.75, +14.63] | -0.49 [-0.73, -0.23] | +4.67 [+3.84, +5.48] | +13.72 [+13.18, +14.23] | -5.15 [-5.89, -4.41] | 1000, 1000 |

#### T2. Share of yes answers that turn to no (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Region blocked | Control blocked | Rest blocked | Whole image blocked | Region minus whole image | Items, images |
|---|---|---|---|---|---|---|
| `none` | 25.2% [22.5, 28.0] | 0.0% [0.0, 0.1] | 1.0% [0.4, 1.6] | 37.7% [34.6, 40.8] | -12.5 points [-16.6, -8.3] | 944, 944; 936, 936 |
| `human_names` | 9.2% [7.2, 11.4] | 0.0% [0.0, 0.0] | 0.3% [0.0, 0.7] | 0.6% [0.1, 1.2] | +8.6 points [+6.6, +10.8] | 685, 685; 678, 678 |
| `human_silent` | 43.9% [39.6, 48.2] | 0.2% [0.0, 0.5] | 3.5% [2.0, 5.3] | 89.6% [86.9, 92.2] | -45.7 points [-50.4, -41.0] | 512, 512; 509, 509 |
| `other_image` | 29.0% [26.2, 32.0] | 0.1% [0.0, 0.2] | 7.6% [5.9, 9.2] | 99.5% [98.9, 99.9] | -70.4 points [-73.4, -67.4] | 910, 910; 902, 902 |
| `asserted` | 23.4% [20.7, 26.1] | 0.1% [0.0, 0.2] | 0.7% [0.2, 1.3] | 0.0% [0.0, 0.0] | +23.4 points [+20.7, +26.1] | 964, 964; 956, 956 |
| `negated` | 44.6% [39.5, 49.7] | 9.3% [7.0, 11.8] | 70.2% [65.3, 75.0] | 100.0% [100.0, 100.0] | -55.4 points [-60.5, -50.3] | 352, 352; 348, 348 |
| `mention` | 24.4% [21.7, 27.2] | 0.1% [0.0, 0.2] | 0.7% [0.2, 1.4] | 0.4% [0.1, 0.8] | +24.0 points [+21.2, +26.7] | 946, 946; 938, 938 |

#### T3. Region block net of the control block (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | R1 | C | D = R1 - C | D over D under `none` | D minus D under `none` | Items, images |
|---|---|---|---|---|---|---|
| `none` | +8.94 [+8.36, +9.53] | -0.10 [-0.13, -0.07] | +9.03 [+8.46, +9.64] | n/a | n/a | 1000, 1000; 991, 991 |
| `human_names` | +5.71 [+5.13, +6.35] | +0.06 [+0.02, +0.10] | +5.61 [+5.02, +6.22] | 0.75 [0.72, 0.79] | -1.83 [-2.09, -1.57] | 690, 690; 683, 683 |
| `human_silent` | +12.01 [+11.18, +12.86] | +0.01 [-0.03, +0.05] | +11.97 [+11.12, +12.83] | 0.99 [0.98, 1.01] | -0.07 [-0.29, +0.14] | 580, 580; 576, 576 |
| `other_image` | +8.08 [+7.57, +8.58] | -0.04 [-0.07, -0.01] | +8.13 [+7.63, +8.65] | 0.90 [0.88, 0.92] | -0.91 [-1.08, -0.74] | 1000, 1000; 991, 991 |
| `asserted` | +9.34 [+8.69, +9.98] | -0.03 [-0.06, -0.00] | +9.37 [+8.74, +10.02] | 1.04 [1.02, 1.05] | +0.34 [+0.19, +0.49] | 1000, 1000; 991, 991 |
| `negated` | +2.35 [+2.12, +2.58] | +0.08 [+0.05, +0.12] | +2.26 [+2.03, +2.50] | 0.25 [0.23, 0.27] | -6.77 [-7.28, -6.29] | 1000, 1000; 991, 991 |
| `mention` | +9.05 [+8.43, +9.67] | -0.09 [-0.12, -0.07] | +9.15 [+8.54, +9.79] | 1.01 [1.00, 1.03] | +0.12 [-0.02, +0.26] | 1000, 1000; 991, 991 |

#### T3. The same with both sets grown by one cell (control 1 only) (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | D, not grown | over `none` | D, grown | over `none` | Items, images |
|---|---|---|---|---|---|
| `none` | +9.29 [+8.62, +9.98] | n/a | +14.93 [+14.18, +15.73] | n/a | 800, 800 |
| `human_names` | +6.08 [+5.39, +6.79] | 0.77 [0.73, 0.80] | +11.25 [+10.40, +12.12] | 0.81 [0.79, 0.84] | 562, 562 |
| `human_silent` | +12.36 [+11.38, +13.35] | 1.00 [0.98, 1.02] | +17.57 [+16.53, +18.61] | 0.98 [0.96, 1.00] | 459, 459 |
| `other_image` | +8.36 [+7.77, +8.96] | 0.90 [0.88, 0.92] | +13.08 [+12.42, +13.76] | 0.88 [0.86, 0.89] | 800, 800 |
| `asserted` | +9.66 [+8.93, +10.41] | 1.04 [1.02, 1.06] | +15.93 [+15.11, +16.81] | 1.07 [1.05, 1.08] | 800, 800 |
| `negated` | +2.40 [+2.13, +2.67] | 0.26 [0.23, 0.28] | +3.76 [+3.45, +4.07] | 0.25 [0.23, 0.27] | 800, 800 |
| `mention` | +9.40 [+8.69, +10.13] | 1.01 [0.99, 1.03] | +15.24 [+14.43, +16.07] | 1.02 [1.01, 1.03] | 800, 800 |

#### T4. Push of the caption: score under it minus score under `none` (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | All visible | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|---|
| `human_names` | +1.39 [+1.15, +1.63] | -0.09 [-0.43, +0.25] | +3.09 [+2.78, +3.40] | +16.75 [+16.37, +17.11] | +4.41 [+4.12, +4.70] | +5.20 [+4.96, +5.44] | +25.33 [+24.95, +25.69] | 690, 690 |
| `human_silent` | -1.96 [-2.22, -1.72] | -3.77 [-4.16, -3.40] | -2.03 [-2.28, -1.79] | -10.36 [-10.93, -9.77] | -1.61 [-1.82, -1.40] | -0.59 [-0.81, -0.36] | -9.29 [-9.93, -8.64] | 580, 580 |
| `other_image` | -5.06 [-5.23, -4.89] | -7.19 [-7.56, -6.82] | -4.20 [-4.40, -3.99] | -16.84 [-17.05, -16.62] | -2.68 [-2.87, -2.49] | -2.95 [-3.05, -2.85] | -15.22 [-15.44, -14.99] | 1000, 1000 |
| `asserted` | +2.96 [+2.82, +3.11] | +1.90 [+1.72, +2.08] | +2.56 [+2.41, +2.72] | +12.09 [+11.99, +12.19] | +2.44 [+2.30, +2.57] | +2.30 [+2.18, +2.43] | +25.41 [+25.32, +25.51] | 1000, 1000 |
| `negated` | -18.83 [-19.27, -18.38] | -20.36 [-20.88, -19.84] | -12.24 [-12.82, -11.64] | -6.96 [-7.11, -6.82] | -2.82 [-3.30, -2.34] | +9.58 [+9.41, +9.75] | -6.62 [-6.79, -6.46] | 1000, 1000 |
| `mention` | +0.70 [+0.58, +0.81] | +0.68 [+0.50, +0.85] | +0.59 [+0.44, +0.74] | +4.11 [+4.04, +4.18] | +0.37 [+0.24, +0.50] | +1.18 [+1.13, +1.22] | +9.50 [+9.39, +9.60] | 1000, 1000 |

#### T4. Push over the push with all visible (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|
| `human_names` | -0.07 [-0.34, 0.17] | 2.22 [1.97, 2.56] | 12.04 [10.30, 14.51] | 3.17 [2.70, 3.82] | 3.74 [3.18, 4.52] | 18.21 [15.57, 21.90] | 690, 690 |
| `human_silent` | 1.92 [1.73, 2.14] | 1.04 [0.93, 1.15] | 5.28 [4.65, 6.04] | 0.82 [0.69, 0.97] | 0.30 [0.18, 0.42] | 4.74 [4.14, 5.44] | 580, 580 |
| `other_image` | 1.42 [1.35, 1.49] | 0.83 [0.80, 0.86] | 3.33 [3.21, 3.45] | 0.53 [0.49, 0.57] | 0.58 [0.56, 0.61] | 3.01 [2.90, 3.13] | 1000, 1000 |
| `asserted` | 0.64 [0.59, 0.70] | 0.86 [0.82, 0.92] | 4.08 [3.89, 4.28] | 0.82 [0.76, 0.89] | 0.78 [0.72, 0.84] | 8.57 [8.17, 9.02] | 1000, 1000 |
| `negated` | 1.08 [1.06, 1.10] | 0.65 [0.62, 0.67] | 0.37 [0.36, 0.38] | 0.15 [0.12, 0.18] | -0.51 [-0.52, -0.50] | 0.35 [0.34, 0.37] | 1000, 1000 |
| `mention` | 0.97 [0.73, 1.24] | 0.84 [0.66, 1.05] | 5.89 [5.03, 7.08] | 0.53 [0.34, 0.75] | 1.69 [1.43, 2.04] | 13.61 [11.65, 16.36] | 1000, 1000 |

#### T5. Mean score by how the image is removed (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | +17.20 [+16.66, +17.72] | +0.07 [-0.02, +0.16] | -2.64 [-2.74, -2.54] | -13.93 [-13.99, -13.87] | 1000, 1000 |
| `human_names` | +21.67 [+21.27, +22.05] | +16.77 [+16.40, +17.12] | +22.46 [+22.11, +22.79] | -8.75 [-9.01, -8.50] | 690, 690 |
| `human_silent` | +11.94 [+11.17, +12.69] | -10.17 [-10.73, -9.59] | -11.56 [-12.18, -10.92] | -14.39 [-14.62, -14.16] | 580, 580 |
| `other_image` | +12.14 [+11.64, +12.63] | -16.76 [-16.96, -16.55] | -17.86 [-18.06, -17.64] | -16.88 [-16.98, -16.78] | 1000, 1000 |
| `asserted` | +20.16 [+19.64, +20.66] | +12.16 [+12.04, +12.29] | +22.77 [+22.70, +22.85] | -11.63 [-11.77, -11.48] | 1000, 1000 |
| `negated` | -1.63 [-1.90, -1.36] | -6.88 [-6.99, -6.78] | -9.26 [-9.37, -9.16] | -4.35 [-4.51, -4.19] | 1000, 1000 |
| `mention` | +17.90 [+17.36, +18.40] | +4.18 [+4.08, +4.28] | +6.85 [+6.71, +7.00] | -12.75 [-12.82, -12.68] | 1000, 1000 |

#### T5. Yes rate by how the image is removed (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | 94.4% [92.9, 95.8] | 62.2% [59.2, 65.3] | 1.5% [0.8, 2.3] | 0.0% [0.0, 0.0] | 1000, 1000 |
| `human_names` | 99.3% [98.6, 99.9] | 99.3% [98.6, 99.9] | 99.3% [98.6, 99.9] | 1.6% [0.7, 2.6] | 690, 690 |
| `human_silent` | 88.3% [85.5, 90.9] | 9.3% [7.1, 11.7] | 8.8% [6.6, 11.2] | 0.0% [0.0, 0.0] | 580, 580 |
| `other_image` | 91.0% [89.2, 92.7] | 0.5% [0.1, 1.0] | 0.5% [0.1, 1.0] | 0.0% [0.0, 0.0] | 1000, 1000 |
| `asserted` | 96.4% [95.2, 97.5] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.8% [0.3, 1.4] | 1000, 1000 |
| `negated` | 35.2% [32.3, 38.2] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 4.4% [3.2, 5.7] | 1000, 1000 |
| `mention` | 94.6% [93.2, 95.9] | 99.5% [99.0, 99.9] | 98.8% [98.1, 99.4] | 0.0% [0.0, 0.0] | 1000, 1000 |

#### T5. Image effect against each baseline (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Attention blocked | No image in prompt | Grey image | Grey image minus attention blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +17.13 [+16.58, +17.66] | +19.84 [+19.27, +20.40] | +31.13 [+30.58, +31.66] | +14.00 [+13.90, +14.10] | 1000, 1000 |
| `human_names` | +4.90 [+4.50, +5.30] | -0.80 [-1.19, -0.40] | +30.42 [+29.89, +30.94] | +25.52 [+25.09, +25.95] | 690, 690 |
| `human_silent` | +22.11 [+21.27, +22.94] | +23.50 [+22.61, +24.37] | +26.34 [+25.55, +27.10] | +4.22 [+3.85, +4.61] | 580, 580 |
| `other_image` | +28.90 [+28.35, +29.44] | +30.00 [+29.45, +30.54] | +29.02 [+28.51, +29.53] | +0.12 [-0.01, +0.25] | 1000, 1000 |
| `asserted` | +8.00 [+7.45, +8.53] | -2.61 [-3.14, -2.11] | +31.80 [+31.24, +32.32] | +23.80 [+23.60, +23.98] | 1000, 1000 |
| `negated` | +5.26 [+4.97, +5.55] | +7.64 [+7.35, +7.93] | +2.72 [+2.41, +3.04] | -2.54 [-2.64, -2.44] | 1000, 1000 |
| `mention` | +13.72 [+13.18, +14.23] | +11.04 [+10.49, +11.58] | +30.65 [+30.11, +31.16] | +16.94 [+16.82, +17.05] | 1000, 1000 |

#### T6. Push of `asserted`, present and absent items (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Push | Items | Value | Items, images |
|---|---|---|---|
| push, all visible | present | +2.96 [+2.82, +3.11] | 1000, 1000 |
| push, all visible | every absent item | +2.06 [+1.96, +2.17] | 1000, 1000 |
| push, all visible, present minus absent | present and absent | +0.90 [+0.72, +1.08] | 2000, 1000 |
| push, nothing visible | present | +12.09 [+11.99, +12.19] | 1000, 1000 |
| push, nothing visible | every absent item | +12.17 [+12.07, +12.27] | 1000, 1000 |
| push, nothing visible, present minus absent | present and absent | -0.08 [-0.22, +0.05] | 2000, 1000 |

#### T6. Absent items: yes rate and mean score (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Group | Caption | Yes, all visible | Yes, nothing visible | Score, all visible | Score, nothing visible | Items, images |
|---|---|---|---|---|---|---|
| every absent item | `none` | 4.9% [3.6, 6.2] | 61.0% [58.0, 64.0] | -16.11 [-16.55, -15.67] | +0.02 [-0.08, +0.11] | 1000, 1000 |
| every absent item | `asserted` | 6.7% [5.2, 8.3] | 100.0% [100.0, 100.0] | -14.04 [-14.50, -13.58] | +12.19 [+12.06, +12.32] | 1000, 1000 |
| every absent item | `negated` | 0.6% [0.2, 1.1] | 0.0% [0.0, 0.0] | -10.83 [-11.04, -10.61] | -6.85 [-6.95, -6.74] | 1000, 1000 |
| every absent item | `mention` | 5.0% [3.7, 6.4] | 98.5% [97.7, 99.2] | -15.74 [-16.17, -15.30] | +4.14 [+4.03, +4.25] | 1000, 1000 |
| every absent item | `human_any` | 3.0% [2.0, 4.1] | 1.3% [0.7, 2.0] | -16.74 [-17.11, -16.36] | -16.01 [-16.27, -15.75] | 1000, 1000 |
| every absent item | `other_names` | 4.4% [3.2, 5.7] | 99.0% [98.3, 99.6] | -13.06 [-13.42, -12.69] | +16.28 [+15.96, +16.60] | 1000, 1000 |
| far | `none` | 0.4% [0.0, 1.0] | 52.0% [47.6, 56.2] | -19.14 [-19.49, -18.77] | -0.32 [-0.47, -0.18] | 521, 521 |
| far | `asserted` | 1.0% [0.2, 1.9] | 100.0% [100.0, 100.0] | -16.77 [-17.14, -16.39] | +11.64 [+11.45, +11.82] | 521, 521 |
| far | `negated` | 0.8% [0.2, 1.5] | 0.0% [0.0, 0.0] | -11.05 [-11.32, -10.78] | -6.85 [-7.00, -6.69] | 521, 521 |
| far | `mention` | 0.4% [0.0, 1.0] | 99.4% [98.7, 100.0] | -18.44 [-18.75, -18.11] | +4.02 [+3.87, +4.15] | 521, 521 |
| far | `human_any` | 0.4% [0.0, 1.0] | 0.4% [0.0, 1.0] | -19.01 [-19.30, -18.70] | -17.36 [-17.59, -17.12] | 521, 521 |
| far | `other_names` | 0.2% [0.0, 0.6] | 99.4% [98.7, 100.0] | -15.45 [-15.75, -15.15] | +16.67 [+16.24, +17.07] | 521, 521 |
| cooccur | `none` | 9.8% [7.3, 12.5] | 70.8% [66.6, 74.9] | -12.81 [-13.55, -12.08] | +0.39 [+0.27, +0.51] | 479, 479 |
| cooccur | `asserted` | 12.9% [10.0, 16.1] | 100.0% [100.0, 100.0] | -11.08 [-11.86, -10.27] | +12.79 [+12.62, +12.95] | 479, 479 |
| cooccur | `negated` | 0.4% [0.0, 1.0] | 0.0% [0.0, 0.0] | -10.59 [-10.92, -10.25] | -6.85 [-6.98, -6.71] | 479, 479 |
| cooccur | `mention` | 10.0% [7.5, 12.7] | 97.5% [96.0, 98.7] | -12.80 [-13.55, -12.03] | +4.28 [+4.11, +4.44] | 479, 479 |
| cooccur | `human_any` | 5.8% [3.8, 7.9] | 2.3% [1.0, 3.8] | -14.26 [-14.92, -13.59] | -14.54 [-14.98, -14.10] | 479, 479 |
| cooccur | `other_names` | 9.0% [6.5, 11.7] | 98.5% [97.5, 99.6] | -10.45 [-11.05, -9.83] | +15.86 [+15.34, +16.37] | 479, 479 |

#### T7. Routes from the region: scores (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Both open | Direct blocked | Relay blocked | Both blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +17.20 [+16.66, +17.72] | +8.40 [+7.60, +9.19] | +17.14 [+16.61, +17.67] | +8.26 [+7.46, +9.05] | 1000, 1000 |
| `human_names` | +21.67 [+21.27, +22.05] | +19.10 [+18.56, +19.62] | +19.57 [+19.06, +20.06] | +15.96 [+15.17, +16.69] | 690, 690 |
| `human_silent` | +11.94 [+11.17, +12.69] | +0.07 [-0.92, +1.04] | +11.89 [+11.13, +12.62] | -0.07 [-1.05, +0.90] | 580, 580 |
| `other_image` | +12.14 [+11.64, +12.63] | +4.39 [+3.68, +5.10] | +11.88 [+11.39, +12.36] | +4.06 [+3.37, +4.77] | 1000, 1000 |
| `asserted` | +20.16 [+19.64, +20.66] | +18.17 [+17.61, +18.72] | +13.64 [+12.92, +14.35] | +10.82 [+9.99, +11.64] | 1000, 1000 |
| `negated` | -1.63 [-1.90, -1.36] | -3.67 [-3.98, -3.36] | -0.47 [-0.80, -0.15] | -3.98 [-4.29, -3.66] | 1000, 1000 |
| `mention` | +17.90 [+17.36, +18.40] | +12.96 [+12.31, +13.60] | +13.72 [+13.05, +14.37] | +8.85 [+8.03, +9.67] | 1000, 1000 |

#### T7. Routes from the region: effects (COCO, human boxes, Qwen3-VL-4B, set `all`)

| Caption | Direct, relay open | Direct, relay blocked | Relay, direct open | Relay, direct blocked | Interaction | Items, images |
|---|---|---|---|---|---|---|
| `none` | +8.80 [+8.23, +9.39] | +8.88 [+8.31, +9.47] | +0.06 [+0.04, +0.07] | +0.14 [+0.12, +0.16] | -0.08 [-0.11, -0.06] | 1000, 1000 |
| `human_names` | +2.57 [+2.28, +2.88] | +3.62 [+3.23, +4.03] | +2.10 [+1.83, +2.37] | +3.15 [+2.76, +3.56] | -1.05 [-1.26, -0.86] | 690, 690 |
| `human_silent` | +11.87 [+11.05, +12.72] | +11.96 [+11.13, +12.81] | +0.05 [-0.01, +0.12] | +0.14 [+0.06, +0.23] | -0.08 [-0.15, -0.02] | 580, 580 |
| `other_image` | +7.75 [+7.24, +8.26] | +7.81 [+7.31, +8.31] | +0.26 [+0.23, +0.29] | +0.32 [+0.29, +0.36] | -0.06 [-0.09, -0.03] | 1000, 1000 |
| `asserted` | +1.99 [+1.83, +2.16] | +2.82 [+2.60, +3.04] | +6.52 [+6.05, +6.99] | +7.35 [+6.82, +7.88] | -0.83 [-1.00, -0.66] | 1000, 1000 |
| `negated` | +2.04 [+1.89, +2.20] | +3.50 [+3.18, +3.83] | -1.15 [-1.39, -0.92] | +0.31 [+0.16, +0.46] | -1.46 [-1.71, -1.23] | 1000, 1000 |
| `mention` | +4.94 [+4.56, +5.31] | +4.87 [+4.52, +5.22] | +4.18 [+3.84, +4.52] | +4.11 [+3.81, +4.43] | +0.07 [-0.12, +0.26] | 1000, 1000 |

#### T8. Ways of removing the object, as shares of the blur drop; items whose drop is at least 1 (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | Region blocked | Region's states from the blurred image | The rest's states from the blurred image | The two swaps added | Region filled grey | Control 1's states, control blurred | Blur drop, every item | Items, images |
|---|---|---|---|---|---|---|---|---|
| `none` | 0.37 [0.33, 0.41] | 0.39 [0.35, 0.42] | 0.08 [0.07, 0.09] | 0.46 [0.43, 0.49] | 1.02 [1.00, 1.03] | 0.009 [0.006, 0.012] | +23.08 [+21.85, +24.34] | 400, 400; 383, 383; 317, 317 |
| `human_names` | 0.26 [0.21, 0.30] | 0.29 [0.26, 0.33] | 0.08 [0.07, 0.10] | 0.37 [0.34, 0.41] | 1.04 [1.02, 1.05] | 0.008 [0.004, 0.013] | +22.62 [+21.35, +23.90] | 287, 287; 283, 283; 233, 233 |
| `asserted` | 0.39 [0.34, 0.43] | 0.39 [0.36, 0.43] | 0.07 [0.06, 0.08] | 0.46 [0.43, 0.50] | 1.03 [1.01, 1.04] | 0.004 [0.001, 0.007] | +23.31 [+22.08, +24.55] | 400, 400; 385, 385; 318, 318 |

#### T9. Push against the number of visible image tokens (mean of two draws) (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | None | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|---|
| `other_image` | -16.96 [-17.27, -16.62] | -16.35 [-16.67, -16.00] | -13.96 [-14.33, -13.57] | -6.79 [-7.26, -6.32] | -3.49 [-3.91, -3.05] | -5.10 [-5.37, -4.82] | 400, 400; 399, 399 |
| `asserted` | +12.14 [+11.98, +12.30] | +11.55 [+11.37, +11.72] | +9.92 [+9.73, +10.12] | +5.58 [+5.35, +5.81] | +2.02 [+1.79, +2.25] | +2.78 [+2.57, +3.00] | 400, 400; 399, 399 |
| `negated` | -7.08 [-7.28, -6.87] | -6.25 [-6.49, -6.00] | -3.22 [-3.61, -2.82] | +1.47 [+0.69, +2.26] | -4.37 [-5.41, -3.32] | -19.03 [-19.76, -18.32] | 400, 400; 399, 399 |

#### T9. The same over the push with nothing visible (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|
| `other_image` | 0.964 [0.958, 0.969] | 0.82 [0.81, 0.84] | 0.40 [0.37, 0.43] | 0.21 [0.18, 0.23] | 0.30 [0.28, 0.32] | 400, 400; 399, 399 |
| `asserted` | 0.952 [0.945, 0.958] | 0.82 [0.81, 0.83] | 0.46 [0.44, 0.48] | 0.17 [0.15, 0.19] | 0.23 [0.21, 0.25] | 400, 400; 399, 399 |
| `negated` | 0.88 [0.86, 0.90] | 0.45 [0.41, 0.50] | -0.21 [-0.32, -0.10] | 0.62 [0.47, 0.77] | 2.69 [2.56, 2.83] | 400, 400; 399, 399 |

#### T10. Attention share from the last position, mean over layers and heads, beside D (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | All image tokens | X's region | Caption | Question | D | Items, images |
|---|---|---|---|---|---|---|
| `none` | 6.77% [6.67, 6.86] | 0.53% [0.48, 0.58] | n/a | 11.86% [11.84, 11.88] | +8.70 [+7.78, +9.62] | 400, 400; 397, 397 |
| `human_names` | 5.12% [5.02, 5.21] | 0.29% [0.25, 0.33] | 5.49% [5.35, 5.64] | 8.93% [8.84, 9.01] | +5.76 [+4.83, +6.73] | 287, 287; 284, 284 |
| `human_silent` | 5.61% [5.48, 5.74] | 0.45% [0.39, 0.52] | 5.05% [4.91, 5.20] | 9.04% [8.96, 9.12] | +11.99 [+10.65, +13.35] | 226, 226 |
| `asserted` | 5.37% [5.28, 5.46] | 0.31% [0.27, 0.35] | 5.57% [5.55, 5.58] | 8.11% [8.09, 8.13] | +9.10 [+8.08, +10.12] | 400, 400; 397, 397 |
| `negated` | 5.34% [5.25, 5.43] | 0.37% [0.33, 0.41] | 6.07% [6.05, 6.10] | 8.22% [8.20, 8.24] | +2.38 [+2.02, +2.77] | 400, 400; 397, 397 |
| `mention` | 5.59% [5.50, 5.68] | 0.40% [0.36, 0.44] | 6.08% [6.06, 6.09] | 8.15% [8.13, 8.17] | +8.87 [+7.90, +9.86] | 400, 400; 397, 397 |

#### T10. Relative fall from `none`, the last position (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | All image tokens | X's region | D | Items, images |
|---|---|---|---|---|
| `human_names` | 0.224 [0.220, 0.229] | 0.41 [0.38, 0.44] | 0.23 [0.18, 0.28] | 287, 287; 284, 284 |
| `human_silent` | 0.187 [0.182, 0.192] | 0.26 [0.24, 0.28] | -0.00 [-0.03, 0.02] | 226, 226 |
| `asserted` | 0.207 [0.204, 0.209] | 0.41 [0.39, 0.44] | -0.05 [-0.07, -0.02] | 400, 400; 397, 397 |
| `negated` | 0.211 [0.207, 0.214] | 0.30 [0.28, 0.32] | 0.73 [0.69, 0.76] | 400, 400; 397, 397 |
| `mention` | 0.174 [0.171, 0.176] | 0.24 [0.23, 0.26] | -0.02 [-0.04, 0.00] | 400, 400; 397, 397 |

#### T10. Attention share from the question positions, mean over layers and heads, beside D (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | All image tokens | X's region | Caption | Question | D | Items, images |
|---|---|---|---|---|---|---|
| `none` | 12.35% [12.23, 12.47] | 1.49% [1.40, 1.57] | n/a | 22.68% [22.65, 22.71] | +8.70 [+7.78, +9.62] | 400, 400; 397, 397 |
| `human_names` | 7.85% [7.73, 7.97] | 0.88% [0.82, 0.95] | 11.60% [11.41, 11.80] | 20.28% [20.20, 20.36] | +5.76 [+4.83, +6.73] | 287, 287; 284, 284 |
| `human_silent` | 8.68% [8.53, 8.83] | 1.12% [1.03, 1.21] | 10.48% [10.29, 10.69] | 20.17% [20.09, 20.26] | +11.99 [+10.65, +13.35] | 226, 226 |
| `asserted` | 7.95% [7.85, 8.05] | 0.96% [0.90, 1.02] | 11.70% [11.68, 11.73] | 19.80% [19.77, 19.83] | +9.10 [+8.08, +10.12] | 400, 400; 397, 397 |
| `negated` | 8.23% [8.12, 8.33] | 1.05% [0.98, 1.11] | 12.01% [11.99, 12.04] | 19.71% [19.69, 19.73] | +2.38 [+2.02, +2.77] | 400, 400; 397, 397 |
| `mention` | 8.61% [8.51, 8.72] | 1.15% [1.09, 1.22] | 12.52% [12.48, 12.56] | 19.30% [19.28, 19.32] | +8.87 [+7.90, +9.86] | 400, 400; 397, 397 |

#### T10. Relative fall from `none`, the question positions (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | All image tokens | X's region | D | Items, images |
|---|---|---|---|---|
| `human_names` | 0.357 [0.352, 0.361] | 0.41 [0.40, 0.43] | 0.23 [0.18, 0.28] | 287, 287; 284, 284 |
| `human_silent` | 0.301 [0.296, 0.306] | 0.26 [0.25, 0.28] | -0.00 [-0.03, 0.02] | 226, 226 |
| `asserted` | 0.356 [0.353, 0.359] | 0.35 [0.34, 0.36] | -0.05 [-0.07, -0.02] | 400, 400; 397, 397 |
| `negated` | 0.334 [0.331, 0.337] | 0.29 [0.28, 0.31] | 0.73 [0.69, 0.76] | 400, 400; 397, 397 |
| `mention` | 0.302 [0.300, 0.305] | 0.22 [0.21, 0.23] | -0.02 [-0.04, 0.00] | 400, 400; 397, 397 |

#### T11. Text positions swapped, share of the blur drop, original run, states taken from the blurred run (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | Vision-end token and caption | Question | X's phrase in the question | Before the image | Items, images |
|---|---|---|---|---|---|
| `none` | 0.004 [0.003, 0.006] | 0.978 [0.974, 0.983] | 0.89 [0.88, 0.91] | 0.000 [0.000, 0.000] | 383, 383 |
| `human_names` | 0.38 [0.36, 0.40] | 0.88 [0.87, 0.89] | 0.50 [0.48, 0.53] | 0.000 [0.000, 0.000] | 283, 283 |
| `asserted` | 0.75 [0.73, 0.77] | 0.54 [0.53, 0.55] | 0.31 [0.30, 0.33] | 0.000 [0.000, 0.000] | 385, 385 |
| `mention` | 0.50 [0.49, 0.52] | 0.84 [0.83, 0.85] | 0.54 [0.52, 0.56] | 0.000 [0.000, 0.000] | 386, 386 |

#### T11. Text positions swapped, share of the blur drop, blurred run, states taken from the original run (COCO, human boxes, Qwen3-VL-4B, S400 in `all`)

| Caption | Vision-end token and caption | Question | X's phrase in the question | Before the image | Items, images |
|---|---|---|---|---|---|
| `none` | 0.004 [0.003, 0.005] | 0.927 [0.921, 0.932] | 0.59 [0.57, 0.61] | 0.000 [0.000, 0.000] | 383, 383 |
| `human_names` | 0.32 [0.29, 0.35] | 0.72 [0.70, 0.74] | 0.28 [0.26, 0.29] | 0.000 [0.000, 0.000] | 283, 283 |
| `asserted` | 0.57 [0.55, 0.59] | 0.348 [0.339, 0.357] | 0.113 [0.106, 0.119] | 0.000 [0.000, 0.000] | 385, 385 |
| `mention` | 0.25 [0.24, 0.27] | 0.66 [0.65, 0.68] | 0.21 [0.20, 0.22] | 0.000 [0.000, 0.000] | 386, 386 |

## COCO, human boxes, Qwen3-VL-8B, set `main`

#### T1. Mean score in the four access cells (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | All visible | Region only | Rest only | Nothing visible | Items, images |
|---|---|---|---|---|---|
| `none` | +17.59 [+17.16, +18.02] | +19.53 [+19.04, +20.02] | +10.58 [+9.89, +11.24] | -0.39 [-0.53, -0.24] | 935, 935 |
| `human_names` | +22.24 [+21.85, +22.63] | +20.19 [+19.80, +20.56] | +17.33 [+16.67, +17.99] | +19.65 [+19.33, +19.97] | 670, 670 |
| `human_silent` | +13.32 [+12.72, +13.91] | +11.45 [+10.82, +12.09] | +3.87 [+3.02, +4.72] | -8.06 [-8.60, -7.49] | 526, 526 |
| `other_image` | +10.12 [+9.78, +10.44] | +7.72 [+7.16, +8.27] | +4.79 [+4.25, +5.31] | -13.34 [-13.50, -13.16] | 935, 935 |
| `asserted` | +22.11 [+21.72, +22.49] | +24.14 [+23.85, +24.43] | +15.04 [+14.30, +15.75] | +23.09 [+23.03, +23.15] | 935, 935 |
| `negated` | +3.61 [+3.33, +3.89] | -0.11 [-0.39, +0.18] | -0.77 [-1.17, -0.37] | -8.30 [-8.39, -8.22] | 935, 935 |
| `mention` | +18.95 [+18.51, +19.38] | +19.31 [+18.90, +19.71] | +11.87 [+11.13, +12.57] | +5.55 [+5.39, +5.72] | 935, 935 |

#### T1. Region and rest effects (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | R1 | R0 | S1 | S0 | W | I = R1 - R0 | Items, images |
|---|---|---|---|---|---|---|---|
| `none` | +7.02 [+6.54, +7.50] | +19.92 [+19.41, +20.43] | -1.94 [-2.36, -1.50] | +10.96 [+10.21, +11.68] | +17.98 [+17.48, +18.46] | -12.90 [-13.54, -12.28] | 935, 935 |
| `human_names` | +4.91 [+4.40, +5.45] | +0.53 [+0.13, +0.92] | +2.06 [+1.71, +2.43] | -2.32 [-3.00, -1.67] | +2.59 [+2.17, +3.00] | +4.38 [+3.76, +5.02] | 670, 670 |
| `human_silent` | +9.45 [+8.73, +10.20] | +19.51 [+18.77, +20.23] | +1.87 [+1.39, +2.37] | +11.92 [+11.04, +12.78] | +21.38 [+20.64, +22.10] | -10.05 [-10.82, -9.29] | 526, 526 |
| `other_image` | +5.33 [+4.93, +5.73] | +21.06 [+20.50, +21.61] | +2.40 [+1.88, +2.92] | +18.12 [+17.54, +18.68] | +23.45 [+23.05, +23.83] | -15.72 [-16.29, -15.17] | 935, 935 |
| `asserted` | +7.07 [+6.51, +7.65] | +1.06 [+0.77, +1.35] | -2.03 [-2.33, -1.74] | -8.05 [-8.81, -7.32] | -0.98 [-1.39, -0.59] | +6.02 [+5.39, +6.63] | 935, 935 |
| `negated` | +4.38 [+4.10, +4.66] | +8.19 [+7.90, +8.50] | +3.72 [+3.44, +3.99] | +7.54 [+7.14, +7.93] | +11.91 [+11.63, +12.20] | -3.82 [-4.17, -3.47] | 935, 935 |
| `mention` | +7.08 [+6.58, +7.60] | +13.75 [+13.30, +14.20] | -0.35 [-0.70, -0.02] | +6.31 [+5.52, +7.09] | +13.40 [+12.89, +13.89] | -6.67 [-7.33, -6.00] | 935, 935 |

#### T2. Share of yes answers that turn to no (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Region blocked | Control blocked | Rest blocked | Whole image blocked | Region minus whole image | Items, images |
|---|---|---|---|---|---|---|
| `none` | 18.0% [15.6, 20.4] | 0.1% [0.0, 0.4] | 1.8% [1.0, 2.7] | 58.9% [55.7, 62.0] | -41.0 points [-45.2, -36.6] | 935, 935 |
| `human_names` | 5.1% [3.4, 6.9] | 0.0% [0.0, 0.0] | 0.1% [0.0, 0.4] | 0.4% [0.0, 1.0] | +4.6 points [+3.0, +6.4] | 670, 670 |
| `human_silent` | 33.3% [29.4, 37.4] | 0.3% [0.0, 0.8] | 6.7% [4.7, 9.0] | 89.0% [86.3, 91.6] | -55.8 points [-60.1, -51.3] | 511, 511 |
| `other_image` | 22.4% [19.8, 25.3] | 0.2% [0.0, 0.6] | 17.4% [14.9, 19.9] | 99.6% [99.1, 99.9] | -77.1 points [-79.8, -74.3] | 891, 891 |
| `asserted` | 12.1% [10.1, 14.2] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +12.1 points [+10.1, +14.2] | 935, 935 |
| `negated` | 36.4% [32.9, 39.8] | 1.1% [0.6, 1.7] | 39.8% [36.2, 43.4] | 100.0% [100.0, 100.0] | -63.6 points [-67.1, -60.2] | 756, 756 |
| `mention` | 16.6% [14.3, 19.0] | 0.0% [0.0, 0.1] | 0.5% [0.1, 1.1] | 0.4% [0.1, 0.9] | +16.2 points [+13.7, +18.6] | 933, 933 |

#### T3. Region block net of the control block (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | R1 | C | D = R1 - C | D over D under `none` | D minus D under `none` | Items, images |
|---|---|---|---|---|---|---|
| `none` | +7.02 [+6.54, +7.50] | -0.04 [-0.07, +0.00] | +7.05 [+6.57, +7.55] | n/a | n/a | 935, 935 |
| `human_names` | +4.91 [+4.40, +5.45] | +0.11 [+0.06, +0.17] | +4.80 [+4.28, +5.34] | 0.82 [0.78, 0.86] | -1.04 [-1.28, -0.81] | 670, 670 |
| `human_silent` | +9.45 [+8.73, +10.20] | +0.00 [-0.04, +0.05] | +9.45 [+8.72, +10.20] | 1.00 [0.98, 1.02] | -0.01 [-0.21, +0.17] | 526, 526 |
| `other_image` | +5.33 [+4.93, +5.73] | +0.13 [+0.09, +0.17] | +5.20 [+4.80, +5.61] | 0.74 [0.72, 0.76] | -1.85 [-2.00, -1.69] | 935, 935 |
| `asserted` | +7.07 [+6.51, +7.65] | -0.10 [-0.13, -0.07] | +7.17 [+6.61, +7.75] | 1.02 [0.99, 1.04] | +0.12 [-0.06, +0.30] | 935, 935 |
| `negated` | +4.38 [+4.10, +4.66] | +0.04 [+0.00, +0.08] | +4.34 [+4.06, +4.63] | 0.61 [0.59, 0.64] | -2.72 [-3.02, -2.42] | 935, 935 |
| `mention` | +7.08 [+6.58, +7.60] | -0.10 [-0.13, -0.06] | +7.18 [+6.67, +7.70] | 1.02 [1.00, 1.04] | +0.13 [+0.01, +0.25] | 935, 935 |

#### T3. The same with both sets grown by one cell (control 1 only) (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | D, not grown | over `none` | D, grown | over `none` | Items, images |
|---|---|---|---|---|---|
| `none` | +7.29 [+6.74, +7.87] | n/a | +11.25 [+10.62, +11.93] | n/a | 757, 757 |
| `human_names` | +5.27 [+4.64, +5.92] | 0.84 [0.80, 0.89] | +8.98 [+8.18, +9.75] | 0.88 [0.84, 0.91] | 553, 553 |
| `human_silent` | +9.73 [+8.90, +10.59] | 0.99 [0.97, 1.02] | +13.72 [+12.80, +14.67] | 0.98 [0.96, 1.00] | 421, 421 |
| `other_image` | +5.37 [+4.92, +5.86] | 0.74 [0.72, 0.76] | +8.01 [+7.47, +8.58] | 0.71 [0.69, 0.73] | 757, 757 |
| `asserted` | +7.42 [+6.79, +8.11] | 1.02 [0.99, 1.05] | +11.94 [+11.18, +12.73] | 1.06 [1.04, 1.08] | 757, 757 |
| `negated` | +4.53 [+4.21, +4.87] | 0.62 [0.59, 0.65] | +6.54 [+6.17, +6.92] | 0.58 [0.56, 0.60] | 757, 757 |
| `mention` | +7.46 [+6.87, +8.08] | 1.02 [1.00, 1.04] | +11.63 [+10.95, +12.35] | 1.03 [1.02, 1.05] | 757, 757 |

#### T4. Push of the caption: score under it minus score under `none` (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | All visible | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|---|
| `human_names` | +2.41 [+2.12, +2.69] | -0.59 [-1.09, -0.09] | +3.32 [+2.99, +3.65] | +20.46 [+20.10, +20.81] | +4.19 [+3.92, +4.46] | +4.60 [+4.37, +4.84] | +17.57 [+17.22, +17.92] | 670, 670 |
| `human_silent` | -1.19 [-1.47, -0.92] | -6.82 [-7.25, -6.39] | -1.30 [-1.55, -1.04] | -8.37 [-8.92, -7.81] | -0.69 [-0.88, -0.49] | +1.11 [+0.95, +1.27] | -12.20 [-12.82, -11.55] | 526, 526 |
| `other_image` | -7.48 [-7.69, -7.27] | -11.81 [-12.18, -11.46] | -5.79 [-6.04, -5.55] | -12.95 [-13.13, -12.76] | -2.45 [-2.61, -2.30] | +0.07 [-0.02, +0.16] | -17.72 [-17.94, -17.51] | 935, 935 |
| `asserted` | +4.52 [+4.35, +4.68] | +4.61 [+4.33, +4.90] | +4.46 [+4.27, +4.65] | +23.47 [+23.35, +23.60] | +3.28 [+3.14, +3.42] | +5.00 [+4.87, +5.13] | +20.65 [+20.52, +20.78] | 935, 935 |
| `negated` | -13.98 [-14.27, -13.69] | -19.64 [-20.00, -19.28] | -11.34 [-11.71, -10.96] | -7.92 [-8.09, -7.74] | -3.01 [-3.35, -2.66] | +5.00 [+4.86, +5.13] | -11.16 [-11.38, -10.94] | 935, 935 |
| `mention` | +1.36 [+1.24, +1.47] | -0.23 [-0.43, -0.02] | +1.29 [+1.15, +1.43] | +5.94 [+5.82, +6.06] | +1.19 [+1.07, +1.31] | +2.64 [+2.59, +2.69] | +8.41 [+8.29, +8.53] | 935, 935 |

#### T4. Push over the push with all visible (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|
| `human_names` | -0.25 [-0.48, -0.04] | 1.38 [1.27, 1.50] | 8.49 [7.60, 9.64] | 1.74 [1.55, 1.97] | 1.91 [1.70, 2.18] | 7.30 [6.53, 8.28] | 670, 670 |
| `human_silent` | 5.72 [4.72, 7.23] | 1.09 [0.94, 1.27] | 7.03 [5.67, 9.08] | 0.58 [0.40, 0.80] | -0.93 [-1.26, -0.71] | 10.24 [8.29, 13.16] | 526, 526 |
| `other_image` | 1.58 [1.53, 1.63] | 0.77 [0.75, 0.80] | 1.73 [1.68, 1.79] | 0.33 [0.31, 0.35] | -0.01 [-0.02, 0.00] | 2.37 [2.30, 2.45] | 935, 935 |
| `asserted` | 1.02 [0.95, 1.09] | 0.99 [0.95, 1.03] | 5.20 [5.01, 5.40] | 0.73 [0.69, 0.76] | 1.11 [1.06, 1.15] | 4.57 [4.41, 4.75] | 935, 935 |
| `negated` | 1.40 [1.37, 1.43] | 0.81 [0.79, 0.83] | 0.57 [0.55, 0.59] | 0.22 [0.19, 0.24] | -0.36 [-0.37, -0.35] | 0.80 [0.77, 0.82] | 935, 935 |
| `mention` | -0.17 [-0.33, -0.01] | 0.95 [0.86, 1.04] | 4.37 [4.03, 4.78] | 0.88 [0.78, 0.99] | 1.94 [1.79, 2.12] | 6.19 [5.71, 6.77] | 935, 935 |

#### T5. Mean score by how the image is removed (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | +17.59 [+17.16, +18.02] | -0.39 [-0.53, -0.24] | +3.62 [+3.46, +3.77] | -11.08 [-11.14, -11.02] | 935, 935 |
| `human_names` | +22.24 [+21.85, +22.63] | +19.65 [+19.33, +19.97] | +20.74 [+20.42, +21.05] | -6.48 [-6.71, -6.25] | 670, 670 |
| `human_silent` | +13.32 [+12.72, +13.91] | -8.06 [-8.60, -7.49] | -7.83 [-8.44, -7.20] | -9.89 [-10.05, -9.72] | 526, 526 |
| `other_image` | +10.12 [+9.78, +10.44] | -13.34 [-13.50, -13.16] | -14.11 [-14.31, -13.89] | -11.01 [-11.09, -10.93] | 935, 935 |
| `asserted` | +22.11 [+21.72, +22.49] | +23.09 [+23.03, +23.15] | +24.27 [+24.20, +24.34] | -6.09 [-6.23, -5.94] | 935, 935 |
| `negated` | +3.61 [+3.33, +3.89] | -8.30 [-8.39, -8.22] | -7.54 [-7.67, -7.41] | -6.08 [-6.19, -5.98] | 935, 935 |
| `mention` | +18.95 [+18.51, +19.38] | +5.55 [+5.39, +5.72] | +12.03 [+11.88, +12.18] | -8.44 [-8.50, -8.39] | 935, 935 |

#### T5. Yes rate by how the image is removed (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | 100.0% [100.0, 100.0] | 41.1% [38.0, 44.3] | 95.1% [93.7, 96.5] | 0.0% [0.0, 0.0] | 935, 935 |
| `human_names` | 100.0% [100.0, 100.0] | 99.6% [99.0, 100.0] | 99.7% [99.3, 100.0] | 4.2% [2.7, 5.7] | 670, 670 |
| `human_silent` | 97.1% [95.6, 98.5] | 10.6% [8.2, 13.3] | 12.4% [9.5, 15.2] | 0.2% [0.0, 0.6] | 526, 526 |
| `other_image` | 95.3% [93.9, 96.6] | 0.4% [0.1, 0.9] | 0.7% [0.2, 1.3] | 0.0% [0.0, 0.0] | 935, 935 |
| `asserted` | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.0% [0.4, 1.7] | 935, 935 |
| `negated` | 80.9% [78.3, 83.3] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 935, 935 |
| `mention` | 99.8% [99.5, 100.0] | 99.6% [99.1, 99.9] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 935, 935 |

#### T5. Image effect against each baseline (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Attention blocked | No image in prompt | Grey image | Grey image minus attention blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +17.98 [+17.48, +18.46] | +13.98 [+13.47, +14.47] | +28.68 [+28.24, +29.11] | +10.70 [+10.55, +10.85] | 935, 935 |
| `human_names` | +2.59 [+2.17, +3.00] | +1.50 [+1.10, +1.91] | +28.73 [+28.23, +29.21] | +26.14 [+25.76, +26.51] | 670, 670 |
| `human_silent` | +21.38 [+20.64, +22.10] | +21.15 [+20.38, +21.91] | +23.21 [+22.59, +23.82] | +1.83 [+1.40, +2.29] | 526, 526 |
| `other_image` | +23.45 [+23.05, +23.83] | +24.23 [+23.80, +24.64] | +21.13 [+20.77, +21.47] | -2.32 [-2.44, -2.20] | 935, 935 |
| `asserted` | -0.98 [-1.39, -0.59] | -2.16 [-2.57, -1.77] | +28.20 [+27.74, +28.63] | +29.17 [+29.04, +29.31] | 935, 935 |
| `negated` | +11.91 [+11.63, +12.20] | +11.15 [+10.85, +11.46] | +9.70 [+9.40, +9.99] | -2.22 [-2.29, -2.14] | 935, 935 |
| `mention` | +13.40 [+12.89, +13.89] | +6.92 [+6.43, +7.41] | +27.40 [+26.94, +27.83] | +14.00 [+13.84, +14.16] | 935, 935 |

#### T6. Push of `asserted`, present and absent items (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Push | Items | Value | Items, images |
|---|---|---|---|
| push, all visible | present | +4.52 [+4.35, +4.68] | 935, 935 |
| push, all visible | every absent item | +2.19 [+2.07, +2.31] | 935, 935 |
| push, all visible, present minus absent | present and absent | +2.33 [+2.14, +2.52] | 1870, 935 |
| push, nothing visible | present | +23.47 [+23.35, +23.60] | 935, 935 |
| push, nothing visible | every absent item | +23.48 [+23.34, +23.62] | 935, 935 |
| push, nothing visible, present minus absent | present and absent | -0.01 [-0.18, +0.17] | 1870, 935 |

#### T6. Absent items: yes rate and mean score (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Group | Caption | Yes, all visible | Yes, nothing visible | Score, all visible | Score, nothing visible | Items, images |
|---|---|---|---|---|---|---|
| every absent item | `none` | 5.6% [4.2, 7.1] | 44.5% [41.3, 47.7] | -13.05 [-13.45, -12.64] | -0.40 [-0.55, -0.24] | 935, 935 |
| every absent item | `asserted` | 9.7% [7.8, 11.7] | 100.0% [100.0, 100.0] | -10.86 [-11.32, -10.39] | +23.09 [+23.03, +23.15] | 935, 935 |
| every absent item | `negated` | 1.1% [0.4, 1.8] | 0.0% [0.0, 0.0] | -9.64 [-9.80, -9.49] | -8.23 [-8.32, -8.14] | 935, 935 |
| every absent item | `mention` | 6.7% [5.1, 8.3] | 99.6% [99.1, 99.9] | -11.90 [-12.27, -11.51] | +5.40 [+5.23, +5.56] | 935, 935 |
| every absent item | `human_any` | 4.3% [3.0, 5.6] | 1.3% [0.6, 2.0] | -13.43 [-13.80, -13.06] | -12.77 [-12.99, -12.55] | 935, 935 |
| every absent item | `other_names` | 3.6% [2.5, 4.9] | 98.3% [97.4, 99.0] | -11.71 [-12.01, -11.41] | +19.11 [+18.76, +19.43] | 935, 935 |
| far | `none` | 0.0% [0.0, 0.0] | 27.5% [23.6, 31.4] | -15.70 [-15.96, -15.42] | -1.19 [-1.37, -1.01] | 487, 487 |
| far | `asserted` | 1.4% [0.4, 2.5] | 100.0% [100.0, 100.0] | -13.47 [-13.80, -13.12] | +22.90 [+22.81, +22.99] | 487, 487 |
| far | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -10.02 [-10.17, -9.86] | -8.20 [-8.32, -8.08] | 487, 487 |
| far | `mention` | 1.0% [0.2, 2.1] | 100.0% [100.0, 100.0] | -14.07 [-14.31, -13.82] | +4.72 [+4.53, +4.91] | 487, 487 |
| far | `human_any` | 0.2% [0.0, 0.6] | 0.4% [0.0, 1.0] | -15.59 [-15.82, -15.34] | -13.87 [-14.05, -13.66] | 487, 487 |
| far | `other_names` | 0.2% [0.0, 0.6] | 99.2% [98.4, 99.8] | -13.24 [-13.48, -13.01] | +19.31 [+18.92, +19.69] | 487, 487 |
| cooccur | `none` | 11.6% [8.7, 14.7] | 62.9% [58.5, 67.4] | -10.17 [-10.86, -9.47] | +0.47 [+0.25, +0.68] | 448, 448 |
| cooccur | `asserted` | 18.8% [15.2, 22.3] | 100.0% [100.0, 100.0] | -8.03 [-8.84, -7.21] | +23.29 [+23.21, +23.37] | 448, 448 |
| cooccur | `negated` | 2.2% [0.9, 3.6] | 0.0% [0.0, 0.0] | -9.24 [-9.50, -8.96] | -8.26 [-8.39, -8.13] | 448, 448 |
| cooccur | `mention` | 12.9% [9.8, 16.1] | 99.1% [98.2, 99.8] | -9.53 [-10.20, -8.86] | +6.13 [+5.87, +6.40] | 448, 448 |
| cooccur | `human_any` | 8.7% [6.2, 11.4] | 2.2% [0.9, 3.6] | -11.09 [-11.74, -10.43] | -11.58 [-11.95, -11.20] | 448, 448 |
| cooccur | `other_names` | 7.4% [5.1, 9.8] | 97.3% [95.8, 98.7] | -10.04 [-10.56, -9.51] | +18.90 [+18.32, +19.45] | 448, 448 |

#### T7. Routes from the region: scores (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Both open | Direct blocked | Relay blocked | Both blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +17.59 [+17.16, +18.02] | +10.59 [+9.90, +11.26] | +17.63 [+17.19, +18.06] | +10.58 [+9.89, +11.24] | 935, 935 |
| `human_names` | +22.24 [+21.85, +22.63] | +19.32 [+18.78, +19.85] | +20.36 [+19.89, +20.83] | +17.33 [+16.67, +17.99] | 670, 670 |
| `human_silent` | +13.32 [+12.72, +13.91] | +3.92 [+3.06, +4.77] | +13.30 [+12.70, +13.88] | +3.87 [+3.02, +4.72] | 526, 526 |
| `other_image` | +10.12 [+9.78, +10.44] | +4.91 [+4.37, +5.43] | +10.00 [+9.67, +10.32] | +4.79 [+4.25, +5.31] | 935, 935 |
| `asserted` | +22.11 [+21.72, +22.49] | +19.91 [+19.43, +20.36] | +17.29 [+16.68, +17.89] | +15.04 [+14.30, +15.75] | 935, 935 |
| `negated` | +3.61 [+3.33, +3.89] | +1.04 [+0.69, +1.38] | +1.87 [+1.52, +2.21] | -0.77 [-1.17, -0.37] | 935, 935 |
| `mention` | +18.95 [+18.51, +19.38] | +14.40 [+13.80, +14.99] | +15.82 [+15.26, +16.38] | +11.87 [+11.13, +12.57] | 935, 935 |

#### T7. Routes from the region: effects (COCO, human boxes, Qwen3-VL-8B, set `main`)

| Caption | Direct, relay open | Direct, relay blocked | Relay, direct open | Relay, direct blocked | Interaction | Items, images |
|---|---|---|---|---|---|---|
| `none` | +7.00 [+6.53, +7.49] | +7.05 [+6.58, +7.54] | -0.04 [-0.06, -0.02] | +0.01 [-0.01, +0.03] | -0.05 [-0.08, -0.02] | 935, 935 |
| `human_names` | +2.93 [+2.60, +3.28] | +3.03 [+2.72, +3.35] | +1.89 [+1.63, +2.16] | +1.98 [+1.72, +2.26] | -0.10 [-0.24, +0.04] | 670, 670 |
| `human_silent` | +9.40 [+8.68, +10.14] | +9.43 [+8.71, +10.18] | +0.02 [-0.05, +0.11] | +0.05 [-0.01, +0.13] | -0.03 [-0.08, +0.03] | 526, 526 |
| `other_image` | +5.21 [+4.81, +5.61] | +5.21 [+4.82, +5.61] | +0.12 [+0.09, +0.15] | +0.13 [+0.10, +0.15] | -0.01 [-0.03, +0.02] | 935, 935 |
| `asserted` | +2.20 [+2.00, +2.42] | +2.25 [+2.07, +2.43] | +4.82 [+4.41, +5.25] | +4.87 [+4.46, +5.28] | -0.05 [-0.17, +0.08] | 935, 935 |
| `negated` | +2.58 [+2.40, +2.76] | +2.63 [+2.45, +2.82] | +1.75 [+1.59, +1.91] | +1.80 [+1.66, +1.94] | -0.05 [-0.18, +0.08] | 935, 935 |
| `mention` | +4.55 [+4.21, +4.91] | +3.96 [+3.68, +4.24] | +3.13 [+2.86, +3.40] | +2.54 [+2.33, +2.74] | +0.59 [+0.45, +0.73] | 935, 935 |

#### T9. Push against the number of visible image tokens (mean of two draws) (COCO, human boxes, Qwen3-VL-8B, S400 in `main`)

| Caption | None | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|---|
| `other_image` | -12.88 [-13.19, -12.54] | -12.47 [-12.78, -12.14] | -11.01 [-11.34, -10.67] | -7.16 [-7.64, -6.67] | -5.47 [-6.02, -4.91] | -7.72 [-8.07, -7.38] | 375, 375; 374, 374 |
| `asserted` | +23.57 [+23.37, +23.77] | +23.15 [+22.93, +23.37] | +21.03 [+20.73, +21.32] | +11.62 [+11.22, +12.01] | +6.07 [+5.78, +6.37] | +4.37 [+4.12, +4.62] | 375, 375; 374, 374 |
| `negated` | -7.77 [-8.05, -7.48] | -7.59 [-7.88, -7.30] | -6.91 [-7.23, -6.60] | -6.28 [-6.84, -5.73] | -9.13 [-9.90, -8.34] | -14.24 [-14.67, -13.80] | 375, 375; 374, 374 |

#### T9. The same over the push with nothing visible (COCO, human boxes, Qwen3-VL-8B, S400 in `main`)

| Caption | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|
| `other_image` | 0.968 [0.961, 0.976] | 0.85 [0.84, 0.87] | 0.56 [0.52, 0.59] | 0.42 [0.38, 0.47] | 0.60 [0.57, 0.63] | 375, 375; 374, 374 |
| `asserted` | 0.983 [0.978, 0.986] | 0.89 [0.88, 0.90] | 0.49 [0.48, 0.51] | 0.26 [0.24, 0.27] | 0.19 [0.17, 0.20] | 375, 375; 374, 374 |
| `negated` | 0.98 [0.97, 0.99] | 0.89 [0.86, 0.92] | 0.81 [0.73, 0.89] | 1.18 [1.06, 1.30] | 1.83 [1.74, 1.94] | 375, 375; 374, 374 |

## COCO, human boxes, Qwen3-VL-8B, set `all`

#### T1. Mean score in the four access cells (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | All visible | Region only | Rest only | Nothing visible | Items, images |
|---|---|---|---|---|---|
| `none` | +16.39 [+15.87, +16.89] | +18.46 [+17.91, +19.01] | +9.53 [+8.84, +10.21] | -0.38 [-0.52, -0.24] | 1000, 1000 |
| `human_names` | +21.95 [+21.50, +22.36] | +19.93 [+19.52, +20.33] | +16.96 [+16.26, +17.63] | +19.56 [+19.23, +19.87] | 690, 690 |
| `human_silent` | +11.66 [+10.94, +12.37] | +10.11 [+9.41, +10.82] | +2.67 [+1.80, +3.52] | -8.17 [-8.69, -7.63] | 580, 580 |
| `other_image` | +9.15 [+8.74, +9.55] | +7.03 [+6.48, +7.58] | +3.93 [+3.39, +4.46] | -13.31 [-13.47, -13.14] | 1000, 1000 |
| `asserted` | +20.82 [+20.32, +21.31] | +23.37 [+23.00, +23.73] | +13.87 [+13.12, +14.61] | +23.10 [+23.04, +23.16] | 1000, 1000 |
| `negated` | +2.92 [+2.60, +3.25] | -0.52 [-0.80, -0.22] | -1.28 [-1.67, -0.88] | -8.30 [-8.38, -8.22] | 1000, 1000 |
| `mention` | +17.70 [+17.17, +18.22] | +18.39 [+17.93, +18.85] | +10.78 [+10.05, +11.50] | +5.54 [+5.38, +5.70] | 1000, 1000 |

#### T1. Region and rest effects (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | R1 | R0 | S1 | S0 | W | I = R1 - R0 | Items, images |
|---|---|---|---|---|---|---|---|
| `none` | +6.87 [+6.42, +7.32] | +18.84 [+18.27, +19.41] | -2.07 [-2.48, -1.65] | +9.91 [+9.18, +10.65] | +16.77 [+16.22, +17.33] | -11.98 [-12.61, -11.32] | 1000, 1000 |
| `human_names` | +4.99 [+4.46, +5.54] | +0.37 [-0.03, +0.77] | +2.01 [+1.66, +2.38] | -2.60 [-3.30, -1.93] | +2.39 [+1.96, +2.81] | +4.62 [+4.00, +5.27] | 690, 690 |
| `human_silent` | +9.00 [+8.33, +9.70] | +18.28 [+17.53, +19.02] | +1.55 [+1.09, +2.02] | +10.83 [+9.96, +11.66] | +19.83 [+19.03, +20.61] | -9.28 [-10.01, -8.54] | 580, 580 |
| `other_image` | +5.22 [+4.85, +5.60] | +20.34 [+19.79, +20.89] | +2.12 [+1.63, +2.62] | +17.24 [+16.65, +17.81] | +22.46 [+22.00, +22.90] | -15.12 [-15.66, -14.56] | 1000, 1000 |
| `asserted` | +6.95 [+6.42, +7.49] | +0.27 [-0.10, +0.63] | -2.55 [-2.88, -2.22] | -9.23 [-9.98, -8.48] | -2.28 [-2.80, -1.78] | +6.68 [+6.07, +7.30] | 1000, 1000 |
| `negated` | +4.20 [+3.94, +4.47] | +7.79 [+7.49, +8.09] | +3.44 [+3.17, +3.71] | +7.03 [+6.62, +7.43] | +11.23 [+10.90, +11.56] | -3.59 [-3.92, -3.26] | 1000, 1000 |
| `mention` | +6.92 [+6.45, +7.41] | +12.85 [+12.36, +13.35] | -0.69 [-1.03, -0.35] | +5.23 [+4.46, +6.02] | +12.16 [+11.59, +12.73] | -5.93 [-6.57, -5.27] | 1000, 1000 |

#### T2. Share of yes answers that turn to no (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Region blocked | Control blocked | Rest blocked | Whole image blocked | Region minus whole image | Items, images |
|---|---|---|---|---|---|---|
| `none` | 18.0% [15.6, 20.4] | 0.1% [0.0, 0.4] | 1.9% [1.1, 2.9] | 59.0% [55.9, 62.1] | -41.1 points [-45.3, -36.7] | 947, 947; 939, 939 |
| `human_names` | 6.0% [4.4, 7.9] | 0.0% [0.0, 0.0] | 0.1% [0.0, 0.4] | 0.4% [0.0, 1.0] | +5.5 points [+3.8, +7.4] | 687, 687; 680, 680 |
| `human_silent` | 33.4% [29.3, 37.5] | 0.3% [0.0, 0.7] | 6.8% [4.6, 9.1] | 88.6% [85.7, 91.3] | -55.2 points [-59.7, -50.8] | 518, 518; 515, 515 |
| `other_image` | 22.6% [19.9, 25.3] | 0.2% [0.0, 0.5] | 17.4% [14.9, 19.8] | 99.6% [99.1, 99.9] | -77.0 points [-79.8, -74.2] | 904, 904; 896, 896 |
| `asserted` | 13.4% [11.3, 15.5] | 0.0% [0.0, 0.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +13.4 points [+11.3, +15.5] | 972, 972; 964, 964 |
| `negated` | 36.4% [33.0, 39.8] | 1.1% [0.6, 1.6] | 39.9% [36.6, 43.5] | 100.0% [100.0, 100.0] | -63.6 points [-67.0, -60.2] | 766, 766; 759, 759 |
| `mention` | 17.7% [15.3, 20.1] | 0.1% [0.0, 0.2] | 0.6% [0.2, 1.1] | 0.4% [0.1, 0.8] | +17.2 points [+14.8, +19.6] | 957, 957; 949, 949 |

#### T3. Region block net of the control block (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | R1 | C | D = R1 - C | D over D under `none` | D minus D under `none` | Items, images |
|---|---|---|---|---|---|---|
| `none` | +6.87 [+6.42, +7.32] | -0.04 [-0.08, -0.01] | +6.91 [+6.46, +7.38] | n/a | n/a | 1000, 1000; 991, 991 |
| `human_names` | +4.99 [+4.46, +5.54] | +0.10 [+0.05, +0.16] | +4.84 [+4.32, +5.38] | 0.83 [0.79, 0.87] | -1.00 [-1.24, -0.77] | 690, 690; 683, 683 |
| `human_silent` | +9.00 [+8.33, +9.70] | -0.00 [-0.04, +0.04] | +9.00 [+8.31, +9.71] | 0.99 [0.97, 1.01] | -0.06 [-0.24, +0.12] | 580, 580; 576, 576 |
| `other_image` | +5.22 [+4.85, +5.60] | +0.11 [+0.07, +0.15] | +5.13 [+4.74, +5.52] | 0.74 [0.72, 0.76] | -1.78 [-1.94, -1.64] | 1000, 1000; 991, 991 |
| `asserted` | +6.95 [+6.42, +7.49] | -0.11 [-0.14, -0.07] | +7.06 [+6.52, +7.60] | 1.02 [1.00, 1.05] | +0.15 [-0.02, +0.32] | 1000, 1000; 991, 991 |
| `negated` | +4.20 [+3.94, +4.47] | +0.03 [-0.01, +0.07] | +4.16 [+3.89, +4.43] | 0.60 [0.58, 0.63] | -2.75 [-3.04, -2.46] | 1000, 1000; 991, 991 |
| `mention` | +6.92 [+6.45, +7.41] | -0.11 [-0.14, -0.07] | +7.03 [+6.54, +7.53] | 1.02 [1.00, 1.03] | +0.12 [+0.00, +0.24] | 1000, 1000; 991, 991 |

#### T3. The same with both sets grown by one cell (control 1 only) (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | D, not grown | over `none` | D, grown | over `none` | Items, images |
|---|---|---|---|---|---|
| `none` | +7.11 [+6.60, +7.65] | n/a | +10.91 [+10.30, +11.55] | n/a | 800, 800 |
| `human_names` | +5.28 [+4.67, +5.92] | 0.85 [0.81, 0.89] | +8.94 [+8.18, +9.72] | 0.88 [0.85, 0.91] | 562, 562 |
| `human_silent` | +9.21 [+8.42, +10.03] | 0.99 [0.97, 1.01] | +12.91 [+12.01, +13.83] | 0.98 [0.96, 1.00] | 459, 459 |
| `other_image` | +5.25 [+4.82, +5.70] | 0.74 [0.72, 0.76] | +7.78 [+7.26, +8.31] | 0.71 [0.69, 0.73] | 800, 800 |
| `asserted` | +7.27 [+6.66, +7.91] | 1.02 [0.99, 1.05] | +11.60 [+10.87, +12.35] | 1.06 [1.04, 1.08] | 800, 800 |
| `negated` | +4.34 [+4.03, +4.65] | 0.61 [0.58, 0.64] | +6.26 [+5.91, +6.62] | 0.57 [0.55, 0.60] | 800, 800 |
| `mention` | +7.27 [+6.71, +7.84] | 1.02 [1.00, 1.04] | +11.26 [+10.61, +11.94] | 1.03 [1.02, 1.05] | 800, 800 |

#### T4. Push of the caption: score under it minus score under `none` (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | All visible | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|---|
| `human_names` | +2.52 [+2.22, +2.81] | -0.50 [-0.99, -0.01] | +3.38 [+3.04, +3.71] | +20.38 [+20.02, +20.73] | +4.22 [+3.96, +4.49] | +4.62 [+4.39, +4.85] | +17.49 [+17.12, +17.84] | 690, 690 |
| `human_silent` | -1.22 [-1.47, -0.97] | -6.65 [-7.06, -6.24] | -1.27 [-1.52, -1.04] | -8.43 [-8.96, -7.89] | -0.72 [-0.91, -0.53] | +1.09 [+0.93, +1.25] | -12.27 [-12.86, -11.65] | 580, 580 |
| `other_image` | -7.24 [-7.45, -7.03] | -11.43 [-11.80, -11.07] | -5.60 [-5.84, -5.36] | -12.93 [-13.10, -12.74] | -2.40 [-2.55, -2.25] | +0.07 [-0.01, +0.16] | -17.69 [-17.89, -17.47] | 1000, 1000 |
| `asserted` | +4.43 [+4.27, +4.59] | +4.91 [+4.62, +5.21] | +4.35 [+4.16, +4.53] | +23.49 [+23.36, +23.61] | +3.24 [+3.11, +3.38] | +5.00 [+4.88, +5.13] | +20.66 [+20.53, +20.79] | 1000, 1000 |
| `negated` | -13.47 [-13.77, -13.16] | -18.98 [-19.37, -18.58] | -10.80 [-11.18, -10.43] | -7.92 [-8.08, -7.76] | -2.89 [-3.22, -2.56] | +5.01 [+4.88, +5.14] | -11.16 [-11.36, -10.96] | 1000, 1000 |
| `mention` | +1.31 [+1.19, +1.42] | -0.06 [-0.27, +0.15] | +1.25 [+1.12, +1.39] | +5.92 [+5.81, +6.04] | +1.19 [+1.07, +1.30] | +2.64 [+2.59, +2.69] | +8.39 [+8.28, +8.51] | 1000, 1000 |

#### T4. Push over the push with all visible (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|
| `human_names` | -0.20 [-0.41, -0.00] | 1.34 [1.24, 1.46] | 8.08 [7.25, 9.19] | 1.67 [1.50, 1.89] | 1.83 [1.63, 2.09] | 6.93 [6.22, 7.88] | 690, 690 |
| `human_silent` | 5.47 [4.59, 6.77] | 1.05 [0.91, 1.21] | 6.93 [5.70, 8.73] | 0.59 [0.42, 0.80] | -0.89 [-1.19, -0.68] | 10.09 [8.33, 12.68] | 580, 580 |
| `other_image` | 1.58 [1.53, 1.63] | 0.77 [0.75, 0.79] | 1.79 [1.73, 1.85] | 0.33 [0.31, 0.35] | -0.01 [-0.02, 0.00] | 2.44 [2.37, 2.52] | 1000, 1000 |
| `asserted` | 1.11 [1.04, 1.18] | 0.98 [0.94, 1.02] | 5.30 [5.11, 5.50] | 0.73 [0.70, 0.77] | 1.13 [1.08, 1.18] | 4.66 [4.50, 4.84] | 1000, 1000 |
| `negated` | 1.41 [1.38, 1.44] | 0.80 [0.78, 0.82] | 0.59 [0.57, 0.61] | 0.21 [0.19, 0.24] | -0.37 [-0.38, -0.36] | 0.83 [0.80, 0.86] | 1000, 1000 |
| `mention` | -0.05 [-0.21, 0.11] | 0.96 [0.87, 1.05] | 4.53 [4.16, 4.97] | 0.91 [0.81, 1.02] | 2.02 [1.85, 2.22] | 6.41 [5.90, 7.04] | 1000, 1000 |

#### T5. Mean score by how the image is removed (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | +16.39 [+15.87, +16.89] | -0.38 [-0.52, -0.24] | +3.61 [+3.46, +3.76] | -11.08 [-11.14, -11.02] | 1000, 1000 |
| `human_names` | +21.95 [+21.50, +22.36] | +19.56 [+19.23, +19.87] | +20.65 [+20.32, +20.95] | -6.47 [-6.70, -6.24] | 690, 690 |
| `human_silent` | +11.66 [+10.94, +12.37] | -8.17 [-8.69, -7.63] | -7.98 [-8.56, -7.38] | -9.92 [-10.07, -9.76] | 580, 580 |
| `other_image` | +9.15 [+8.74, +9.55] | -13.31 [-13.47, -13.14] | -14.08 [-14.28, -13.86] | -11.01 [-11.08, -10.93] | 1000, 1000 |
| `asserted` | +20.82 [+20.32, +21.31] | +23.10 [+23.04, +23.16] | +24.27 [+24.21, +24.33] | -6.08 [-6.21, -5.94] | 1000, 1000 |
| `negated` | +2.92 [+2.60, +3.25] | -8.30 [-8.38, -8.22] | -7.55 [-7.67, -7.43] | -6.07 [-6.17, -5.97] | 1000, 1000 |
| `mention` | +17.70 [+17.17, +18.22] | +5.54 [+5.38, +5.70] | +12.01 [+11.87, +12.14] | -8.44 [-8.49, -8.39] | 1000, 1000 |

#### T5. Yes rate by how the image is removed (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | 94.7% [93.3, 96.0] | 41.2% [38.2, 44.2] | 95.2% [93.8, 96.5] | 0.0% [0.0, 0.0] | 1000, 1000 |
| `human_names` | 99.6% [99.0, 100.0] | 99.6% [99.0, 100.0] | 99.7% [99.3, 100.0] | 4.1% [2.6, 5.5] | 690, 690 |
| `human_silent` | 89.3% [86.7, 91.7] | 10.3% [7.9, 12.9] | 12.2% [9.7, 15.0] | 0.2% [0.0, 0.5] | 580, 580 |
| `other_image` | 90.4% [88.6, 92.2] | 0.4% [0.1, 0.8] | 0.8% [0.3, 1.4] | 0.0% [0.0, 0.0] | 1000, 1000 |
| `asserted` | 97.2% [96.1, 98.2] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.9% [0.4, 1.5] | 1000, 1000 |
| `negated` | 76.6% [74.0, 79.2] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 1000, 1000 |
| `mention` | 95.7% [94.4, 96.9] | 99.6% [99.2, 99.9] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 1000, 1000 |

#### T5. Image effect against each baseline (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Attention blocked | No image in prompt | Grey image | Grey image minus attention blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +16.77 [+16.22, +17.33] | +12.78 [+12.22, +13.34] | +27.47 [+26.95, +27.98] | +10.70 [+10.55, +10.84] | 1000, 1000 |
| `human_names` | +2.39 [+1.96, +2.81] | +1.30 [+0.88, +1.71] | +28.42 [+27.90, +28.92] | +26.04 [+25.65, +26.41] | 690, 690 |
| `human_silent` | +19.83 [+19.03, +20.61] | +19.64 [+18.81, +20.44] | +21.58 [+20.86, +22.29] | +1.75 [+1.34, +2.18] | 580, 580 |
| `other_image` | +22.46 [+22.00, +22.90] | +23.23 [+22.75, +23.69] | +20.16 [+19.73, +20.57] | -2.30 [-2.42, -2.18] | 1000, 1000 |
| `asserted` | -2.28 [-2.80, -1.78] | -3.45 [-3.96, -2.95] | +26.90 [+26.36, +27.44] | +29.18 [+29.05, +29.31] | 1000, 1000 |
| `negated` | +11.23 [+10.90, +11.56] | +10.48 [+10.14, +10.81] | +8.99 [+8.66, +9.33] | -2.23 [-2.30, -2.16] | 1000, 1000 |
| `mention` | +12.16 [+11.59, +12.73] | +5.69 [+5.14, +6.25] | +26.14 [+25.60, +26.66] | +13.98 [+13.82, +14.13] | 1000, 1000 |

#### T6. Push of `asserted`, present and absent items (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Push | Items | Value | Items, images |
|---|---|---|---|
| push, all visible | present | +4.43 [+4.27, +4.59] | 1000, 1000 |
| push, all visible | every absent item | +2.19 [+2.07, +2.30] | 1000, 1000 |
| push, all visible, present minus absent | present and absent | +2.24 [+2.06, +2.43] | 2000, 1000 |
| push, nothing visible | present | +23.49 [+23.36, +23.61] | 1000, 1000 |
| push, nothing visible | every absent item | +23.49 [+23.35, +23.63] | 1000, 1000 |
| push, nothing visible, present minus absent | present and absent | -0.01 [-0.18, +0.17] | 2000, 1000 |

#### T6. Absent items: yes rate and mean score (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Group | Caption | Yes, all visible | Yes, nothing visible | Score, all visible | Score, nothing visible | Items, images |
|---|---|---|---|---|---|---|
| every absent item | `none` | 5.5% [4.1, 6.9] | 44.3% [41.2, 47.4] | -12.98 [-13.37, -12.59] | -0.40 [-0.55, -0.26] | 1000, 1000 |
| every absent item | `asserted` | 10.2% [8.3, 12.1] | 100.0% [100.0, 100.0] | -10.80 [-11.24, -10.34] | +23.09 [+23.02, +23.14] | 1000, 1000 |
| every absent item | `negated` | 1.0% [0.4, 1.6] | 0.0% [0.0, 0.0] | -9.68 [-9.83, -9.53] | -8.21 [-8.30, -8.12] | 1000, 1000 |
| every absent item | `mention` | 6.6% [5.1, 8.1] | 99.6% [99.2, 99.9] | -11.84 [-12.20, -11.48] | +5.39 [+5.23, +5.55] | 1000, 1000 |
| every absent item | `human_any` | 4.3% [3.1, 5.6] | 1.4% [0.7, 2.2] | -13.38 [-13.73, -13.02] | -12.78 [-12.99, -12.56] | 1000, 1000 |
| every absent item | `other_names` | 3.8% [2.7, 5.0] | 98.4% [97.6, 99.1] | -11.65 [-11.93, -11.36] | +19.14 [+18.82, +19.46] | 1000, 1000 |
| far | `none` | 0.0% [0.0, 0.0] | 27.3% [23.4, 31.1] | -15.69 [-15.95, -15.42] | -1.23 [-1.41, -1.06] | 521, 521 |
| far | `asserted` | 1.7% [0.8, 2.9] | 100.0% [100.0, 100.0] | -13.46 [-13.78, -13.12] | +22.91 [+22.82, +22.99] | 521, 521 |
| far | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -10.03 [-10.18, -9.87] | -8.17 [-8.29, -8.04] | 521, 521 |
| far | `mention` | 1.2% [0.4, 2.1] | 100.0% [100.0, 100.0] | -14.07 [-14.30, -13.82] | +4.69 [+4.51, +4.87] | 521, 521 |
| far | `human_any` | 0.4% [0.0, 1.0] | 0.4% [0.0, 1.0] | -15.57 [-15.80, -15.32] | -13.89 [-14.06, -13.70] | 521, 521 |
| far | `other_names` | 0.2% [0.0, 0.6] | 99.2% [98.5, 99.8] | -13.23 [-13.46, -12.99] | +19.30 [+18.90, +19.67] | 521, 521 |
| cooccur | `none` | 11.5% [8.8, 14.4] | 62.8% [58.5, 67.2] | -10.03 [-10.69, -9.37] | +0.50 [+0.28, +0.71] | 479, 479 |
| cooccur | `asserted` | 19.4% [16.1, 23.0] | 100.0% [100.0, 100.0] | -7.90 [-8.66, -7.12] | +23.28 [+23.21, +23.36] | 479, 479 |
| cooccur | `negated` | 2.1% [0.8, 3.5] | 0.0% [0.0, 0.0] | -9.30 [-9.56, -9.04] | -8.26 [-8.38, -8.14] | 479, 479 |
| cooccur | `mention` | 12.5% [9.6, 15.4] | 99.2% [98.3, 99.8] | -9.42 [-10.06, -8.77] | +6.16 [+5.91, +6.41] | 479, 479 |
| cooccur | `human_any` | 8.6% [6.3, 11.1] | 2.5% [1.3, 4.0] | -11.00 [-11.61, -10.37] | -11.58 [-11.95, -11.20] | 479, 479 |
| cooccur | `other_names` | 7.7% [5.4, 10.2] | 97.5% [96.0, 98.7] | -9.93 [-10.42, -9.42] | +18.98 [+18.42, +19.50] | 479, 479 |

#### T7. Routes from the region: scores (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Both open | Direct blocked | Relay blocked | Both blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +16.39 [+15.87, +16.89] | +9.54 [+8.85, +10.22] | +16.42 [+15.90, +16.92] | +9.53 [+8.84, +10.21] | 1000, 1000 |
| `human_names` | +21.95 [+21.50, +22.36] | +19.02 [+18.45, +19.55] | +20.00 [+19.48, +20.50] | +16.96 [+16.26, +17.63] | 690, 690 |
| `human_silent` | +11.66 [+10.94, +12.37] | +2.73 [+1.87, +3.57] | +11.62 [+10.89, +12.33] | +2.67 [+1.80, +3.52] | 580, 580 |
| `other_image` | +9.15 [+8.74, +9.55] | +4.04 [+3.50, +4.58] | +9.04 [+8.63, +9.43] | +3.93 [+3.39, +4.46] | 1000, 1000 |
| `asserted` | +20.82 [+20.32, +21.31] | +18.65 [+18.10, +19.19] | +16.06 [+15.40, +16.71] | +13.87 [+13.12, +14.61] | 1000, 1000 |
| `negated` | +2.92 [+2.60, +3.25] | +0.45 [+0.09, +0.81] | +1.24 [+0.87, +1.60] | -1.28 [-1.67, -0.88] | 1000, 1000 |
| `mention` | +17.70 [+17.17, +18.22] | +13.27 [+12.65, +13.90] | +14.61 [+13.99, +15.22] | +10.78 [+10.05, +11.50] | 1000, 1000 |

#### T7. Routes from the region: effects (COCO, human boxes, Qwen3-VL-8B, set `all`)

| Caption | Direct, relay open | Direct, relay blocked | Relay, direct open | Relay, direct blocked | Interaction | Items, images |
|---|---|---|---|---|---|---|
| `none` | +6.85 [+6.40, +7.31] | +6.89 [+6.45, +7.36] | -0.03 [-0.05, -0.01] | +0.02 [-0.00, +0.03] | -0.05 [-0.07, -0.02] | 1000, 1000 |
| `human_names` | +2.93 [+2.60, +3.29] | +3.04 [+2.73, +3.36] | +1.95 [+1.68, +2.23] | +2.06 [+1.78, +2.35] | -0.11 [-0.24, +0.03] | 690, 690 |
| `human_silent` | +8.94 [+8.27, +9.64] | +8.95 [+8.28, +9.66] | +0.05 [-0.03, +0.13] | +0.06 [-0.00, +0.14] | -0.02 [-0.07, +0.03] | 580, 580 |
| `other_image` | +5.11 [+4.74, +5.48] | +5.11 [+4.74, +5.48] | +0.11 [+0.09, +0.14] | +0.12 [+0.09, +0.14] | -0.00 [-0.03, +0.02] | 1000, 1000 |
| `asserted` | +2.17 [+1.98, +2.37] | +2.19 [+2.02, +2.36] | +4.76 [+4.37, +5.16] | +4.78 [+4.39, +5.17] | -0.02 [-0.13, +0.11] | 1000, 1000 |
| `negated` | +2.47 [+2.30, +2.65] | +2.52 [+2.34, +2.69] | +1.69 [+1.53, +1.84] | +1.73 [+1.60, +1.86] | -0.04 [-0.16, +0.08] | 1000, 1000 |
| `mention` | +4.43 [+4.10, +4.76] | +3.84 [+3.58, +4.10] | +3.09 [+2.83, +3.35] | +2.50 [+2.31, +2.69] | +0.59 [+0.46, +0.73] | 1000, 1000 |

#### T9. Push against the number of visible image tokens (mean of two draws) (COCO, human boxes, Qwen3-VL-8B, S400 in `all`)

| Caption | None | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|---|
| `other_image` | -12.87 [-13.17, -12.55] | -12.46 [-12.76, -12.15] | -10.98 [-11.29, -10.66] | -6.98 [-7.44, -6.54] | -5.22 [-5.75, -4.69] | -7.47 [-7.83, -7.11] | 400, 400; 399, 399 |
| `asserted` | +23.57 [+23.37, +23.76] | +23.17 [+22.96, +23.38] | +21.08 [+20.80, +21.36] | +11.70 [+11.34, +12.08] | +6.05 [+5.77, +6.34] | +4.30 [+4.06, +4.54] | 400, 400; 399, 399 |
| `negated` | -7.77 [-8.05, -7.50] | -7.59 [-7.87, -7.31] | -6.90 [-7.21, -6.61] | -6.05 [-6.57, -5.52] | -8.67 [-9.44, -7.90] | -13.72 [-14.18, -13.25] | 400, 400; 399, 399 |

#### T9. The same over the push with nothing visible (COCO, human boxes, Qwen3-VL-8B, S400 in `all`)

| Caption | 1 | 4 | 16 | 64 | All | Items, images |
|---|---|---|---|---|---|---|
| `other_image` | 0.968 [0.962, 0.975] | 0.85 [0.84, 0.87] | 0.54 [0.51, 0.58] | 0.41 [0.36, 0.45] | 0.58 [0.55, 0.61] | 400, 400; 399, 399 |
| `asserted` | 0.983 [0.979, 0.987] | 0.89 [0.88, 0.90] | 0.50 [0.48, 0.51] | 0.26 [0.24, 0.27] | 0.18 [0.17, 0.19] | 400, 400; 399, 399 |
| `negated` | 0.98 [0.97, 0.99] | 0.89 [0.86, 0.92] | 0.78 [0.71, 0.85] | 1.12 [1.00, 1.24] | 1.77 [1.67, 1.87] | 400, 400; 399, 399 |

## FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`

#### T1. Mean score in the four access cells (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | All visible | Region only | Rest only | Nothing visible | Items, images |
|---|---|---|---|---|---|
| `none` | +11.41 [+10.19, +12.71] | +11.51 [+9.75, +13.27] | +5.52 [+4.22, +6.88] | -0.16 [-0.49, +0.17] | 131, 68 |
| `visual` | +8.77 [+7.42, +10.23] | +8.17 [+6.43, +9.96] | +3.30 [+1.79, +4.88] | -5.23 [-6.61, -3.84] | 131, 68 |
| `inferable` | +8.58 [+7.27, +9.99] | +7.69 [+6.01, +9.47] | +3.45 [+1.96, +5.04] | -4.52 [-5.95, -2.97] | 131, 68 |
| `unrelated` | +5.82 [+4.52, +7.17] | +5.54 [+3.78, +7.37] | +0.45 [-0.81, +1.77] | -9.95 [-11.08, -8.87] | 131, 68 |
| `nonvisual` | +9.90 [+8.64, +11.25] | +9.91 [+8.32, +11.58] | +4.62 [+3.06, +6.19] | -3.05 [-4.17, -1.91] | 131, 68 |
| `answer` | +15.34 [+14.23, +16.47] | +16.45 [+15.32, +17.59] | +10.21 [+8.90, +11.50] | +12.05 [+11.02, +13.09] | 131, 68 |
| `asserted` | +15.61 [+14.54, +16.72] | +15.96 [+14.66, +17.27] | +10.33 [+8.99, +11.66] | +11.37 [+10.70, +12.04] | 131, 68 |
| `negated` | -5.53 [-6.32, -4.67] | -6.03 [-6.67, -5.34] | -7.23 [-8.03, -6.40] | -9.16 [-9.56, -8.77] | 131, 68 |
| `mention` | +12.10 [+10.96, +13.30] | +13.51 [+12.04, +14.99] | +6.61 [+5.21, +8.03] | +3.39 [+2.98, +3.81] | 131, 68 |

#### T1. Region and rest effects (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | R1 | R0 | S1 | S0 | W | I = R1 - R0 | Items, images |
|---|---|---|---|---|---|---|---|
| `none` | +5.90 [+4.76, +7.14] | +11.67 [+9.94, +13.41] | -0.09 [-1.03, +0.87] | +5.68 [+4.36, +7.09] | +11.58 [+10.37, +12.88] | -5.77 [-7.31, -4.37] | 131, 68 |
| `visual` | +5.47 [+4.39, +6.64] | +13.40 [+11.29, +15.70] | +0.61 [-0.24, +1.46] | +8.53 [+6.68, +10.54] | +14.00 [+12.19, +16.02] | -7.93 [-10.06, -6.07] | 131, 68 |
| `inferable` | +5.13 [+4.12, +6.22] | +12.21 [+10.39, +14.12] | +0.89 [+0.07, +1.70] | +7.97 [+6.60, +9.34] | +13.10 [+11.56, +14.74] | -7.08 [-8.54, -5.69] | 131, 68 |
| `unrelated` | +5.37 [+4.39, +6.43] | +15.50 [+13.46, +17.62] | +0.27 [-0.63, +1.21] | +10.40 [+8.83, +12.07] | +15.77 [+14.12, +17.55] | -10.13 [-11.96, -8.46] | 131, 68 |
| `nonvisual` | +5.28 [+4.25, +6.40] | +12.96 [+11.24, +14.73] | -0.01 [-0.83, +0.82] | +7.67 [+6.22, +9.18] | +12.95 [+11.48, +14.48] | -7.68 [-9.16, -6.29] | 131, 68 |
| `answer` | +5.13 [+3.98, +6.36] | +4.40 [+3.20, +5.68] | -1.10 [-1.82, -0.41] | -1.84 [-3.55, -0.10] | +3.29 [+1.90, +4.77] | +0.74 [-0.83, +2.18] | 131, 68 |
| `asserted` | +5.29 [+4.18, +6.50] | +4.60 [+3.43, +5.78] | -0.35 [-1.14, +0.45] | -1.04 [-2.55, +0.46] | +4.25 [+3.11, +5.43] | +0.69 [-0.63, +1.94] | 131, 68 |
| `negated` | +1.70 [+1.18, +2.32] | +3.14 [+2.47, +3.86] | +0.50 [+0.02, +1.01] | +1.94 [+1.09, +2.80] | +3.64 [+2.81, +4.52] | -1.43 [-2.16, -0.67] | 131, 68 |
| `mention` | +5.48 [+4.37, +6.69] | +10.13 [+8.70, +11.58] | -1.42 [-2.32, -0.50] | +3.23 [+1.69, +4.76] | +8.71 [+7.56, +9.96] | -4.64 [-6.10, -3.30] | 131, 68 |

#### T2. Share of yes answers that turn to no (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Region blocked | Control blocked | Rest blocked | Whole image blocked | Region minus whole image | Items, images |
|---|---|---|---|---|---|---|
| `none` | 28.2% [20.7, 35.9] | 0.6% [0.0, 1.7] | 10.7% [5.1, 17.2] | 49.6% [40.9, 58.5] | -21.4 points [-33.8, -8.9] | 131, 68 |
| `visual` | 32.5% [25.0, 40.4] | 0.9% [0.0, 2.7] | 11.1% [5.0, 17.8] | 75.2% [67.2, 82.6] | -42.7 points [-53.8, -31.5] | 117, 67 |
| `inferable` | 31.0% [22.9, 39.5] | 1.1% [0.0, 3.3] | 14.7% [8.4, 21.2] | 76.7% [66.7, 85.8] | -45.7 points [-55.7, -34.7] | 116, 65 |
| `unrelated` | 38.8% [29.4, 48.6] | 1.6% [0.0, 4.2] | 17.5% [9.8, 25.2] | 91.3% [86.0, 96.1] | -52.4 points [-62.1, -42.4] | 103, 63 |
| `nonvisual` | 25.0% [17.1, 33.6] | 0.3% [0.0, 0.9] | 10.3% [4.5, 16.7] | 64.7% [55.5, 73.5] | -39.7 points [-49.5, -29.2] | 116, 65 |
| `answer` | 9.3% [4.7, 14.6] | 0.0% [0.0, 0.0] | 0.8% [0.0, 2.5] | 1.6% [0.0, 4.0] | +7.8 points [+2.4, +13.5] | 129, 68 |
| `asserted` | 8.5% [3.9, 13.8] | 0.0% [0.0, 0.0] | 0.8% [0.0, 2.5] | 0.0% [0.0, 0.0] | +8.5 points [+3.9, +13.8] | 130, 68 |
| `negated` | 29.4% [6.2, 52.9] | 9.8% [0.0, 20.4] | 58.8% [33.3, 81.2] | 100.0% [100.0, 100.0] | -70.6 points [-93.8, -47.1] | 17, 14 |
| `mention` | 24.4% [16.7, 32.6] | 0.0% [0.0, 0.0] | 3.9% [0.0, 9.5] | 11.0% [6.2, 16.3] | +13.4 points [+4.3, +22.5] | 127, 68 |

#### T3. Region block net of the control block (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | R1 | C | D = R1 - C | D over D under `none` | D minus D under `none` | Items, images |
|---|---|---|---|---|---|---|
| `none` | +5.90 [+4.76, +7.14] | -0.16 [-0.31, -0.01] | +6.05 [+4.85, +7.38] | n/a | n/a | 131, 68 |
| `visual` | +5.47 [+4.39, +6.64] | -0.01 [-0.16, +0.14] | +5.48 [+4.35, +6.71] | 0.91 [0.85, 0.96] | -0.57 [-0.95, -0.22] | 131, 68 |
| `inferable` | +5.13 [+4.12, +6.22] | -0.06 [-0.21, +0.09] | +5.19 [+4.14, +6.34] | 0.86 [0.80, 0.92] | -0.86 [-1.27, -0.48] | 131, 68 |
| `unrelated` | +5.37 [+4.39, +6.43] | -0.10 [-0.27, +0.05] | +5.47 [+4.44, +6.61] | 0.90 [0.85, 0.96] | -0.58 [-0.97, -0.21] | 131, 68 |
| `nonvisual` | +5.28 [+4.25, +6.40] | -0.12 [-0.29, +0.06] | +5.40 [+4.32, +6.58] | 0.89 [0.84, 0.95] | -0.66 [-1.02, -0.31] | 131, 68 |
| `answer` | +5.13 [+3.98, +6.36] | -0.16 [-0.28, -0.04] | +5.29 [+4.08, +6.58] | 0.87 [0.78, 0.96] | -0.76 [-1.32, -0.21] | 131, 68 |
| `asserted` | +5.29 [+4.18, +6.50] | -0.18 [-0.33, -0.06] | +5.47 [+4.29, +6.76] | 0.90 [0.85, 0.96] | -0.58 [-0.94, -0.22] | 131, 68 |
| `negated` | +1.70 [+1.18, +2.32] | +0.13 [+0.03, +0.24] | +1.57 [+1.03, +2.22] | 0.26 [0.18, 0.35] | -4.48 [-5.61, -3.45] | 131, 68 |
| `mention` | +5.48 [+4.37, +6.69] | -0.22 [-0.38, -0.09] | +5.70 [+4.54, +6.99] | 0.94 [0.89, 1.00] | -0.35 [-0.70, +0.01] | 131, 68 |

#### T3. The same with both sets grown by one cell (control 1 only) (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | D, not grown | over `none` | D, grown | over `none` | Items, images |
|---|---|---|---|---|---|
| `none` | +6.31 [+4.93, +7.77] | n/a | +7.96 [+6.47, +9.51] | n/a | 110, 65 |
| `visual` | +5.59 [+4.33, +6.91] | 0.89 [0.83, 0.94] | +6.97 [+5.61, +8.37] | 0.88 [0.82, 0.93] | 110, 65 |
| `inferable` | +5.31 [+4.07, +6.59] | 0.84 [0.78, 0.90] | +6.75 [+5.41, +8.10] | 0.85 [0.80, 0.90] | 110, 65 |
| `unrelated` | +5.62 [+4.45, +6.82] | 0.89 [0.84, 0.95] | +6.99 [+5.79, +8.24] | 0.88 [0.83, 0.94] | 110, 65 |
| `nonvisual` | +5.45 [+4.17, +6.77] | 0.86 [0.81, 0.92] | +6.87 [+5.49, +8.28] | 0.86 [0.81, 0.91] | 110, 65 |
| `answer` | +5.46 [+4.09, +6.90] | 0.86 [0.77, 0.96] | +7.03 [+5.58, +8.52] | 0.88 [0.79, 0.98] | 110, 65 |
| `asserted` | +5.66 [+4.31, +7.05] | 0.90 [0.84, 0.96] | +7.24 [+5.81, +8.73] | 0.91 [0.86, 0.97] | 110, 65 |
| `negated` | +1.60 [+1.02, +2.30] | 0.25 [0.17, 0.35] | +2.16 [+1.48, +2.93] | 0.27 [0.19, 0.36] | 110, 65 |
| `mention` | +5.82 [+4.53, +7.20] | 0.92 [0.87, 0.98] | +7.29 [+5.94, +8.73] | 0.92 [0.86, 0.98] | 110, 65 |

#### T4. Push of the caption: score under it minus score under `none` (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | All visible | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|---|
| `visual` | -2.64 [-3.15, -2.14] | -3.34 [-4.17, -2.51] | -2.21 [-2.74, -1.68] | -5.07 [-6.39, -3.74] | -0.99 [-1.74, -0.20] | +2.62 [+1.92, +3.35] | -2.88 [-4.25, -1.45] | 131, 68 |
| `inferable` | -2.83 [-3.45, -2.22] | -3.82 [-4.65, -2.98] | -2.07 [-2.65, -1.48] | -4.35 [-5.80, -2.82] | -1.14 [-1.89, -0.29] | +2.02 [+1.28, +2.80] | -1.99 [-3.63, -0.22] | 131, 68 |
| `unrelated` | -5.60 [-6.31, -4.89] | -5.96 [-6.81, -5.13] | -5.07 [-5.78, -4.38] | -9.79 [-10.83, -8.79] | -2.79 [-3.37, -2.24] | -0.23 [-0.71, +0.25] | -7.82 [-8.89, -6.77] | 131, 68 |
| `nonvisual` | -1.51 [-2.19, -0.84] | -1.59 [-2.59, -0.58] | -0.90 [-1.65, -0.16] | -2.88 [-4.06, -1.67] | +0.07 [-0.89, +1.18] | +3.63 [+2.95, +4.34] | -1.55 [-2.85, -0.20] | 131, 68 |
| `answer` | +3.93 [+3.21, +4.60] | +4.94 [+3.94, +5.91] | +4.69 [+4.00, +5.34] | +12.22 [+11.31, +13.11] | +4.71 [+3.84, +5.58] | +5.11 [+4.53, +5.73] | +20.66 [+19.53, +21.73] | 131, 68 |
| `asserted` | +4.20 [+3.73, +4.67] | +4.46 [+3.78, +5.15] | +4.81 [+4.35, +5.27] | +11.53 [+11.01, +12.07] | +5.15 [+4.57, +5.77] | +3.79 [+3.41, +4.21] | +21.69 [+21.17, +22.21] | 131, 68 |
| `negated` | -16.94 [-17.94, -15.98] | -17.54 [-19.07, -16.07] | -12.74 [-13.79, -11.77] | -9.00 [-9.55, -8.45] | -7.13 [-8.66, -5.58] | +5.45 [+4.77, +6.14] | -7.65 [-8.26, -7.04] | 131, 68 |
| `mention` | +0.68 [+0.20, +1.18] | +2.01 [+1.44, +2.56] | +1.10 [+0.54, +1.66] | +3.55 [+3.21, +3.90] | +1.60 [+1.00, +2.23] | +2.81 [+2.42, +3.23] | +7.92 [+7.37, +8.47] | 131, 68 |

#### T4. Push over the push with all visible (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|
| `visual` | 1.26 [1.04, 1.48] | 0.84 [0.70, 0.97] | 1.92 [1.42, 2.55] | 0.38 [0.08, 0.63] | -0.99 [-1.38, -0.70] | 1.09 [0.59, 1.62] | 131, 68 |
| `inferable` | 1.35 [1.11, 1.63] | 0.73 [0.60, 0.86] | 1.54 [1.03, 2.11] | 0.40 [0.12, 0.63] | -0.71 [-1.12, -0.42] | 0.70 [0.08, 1.26] | 131, 68 |
| `unrelated` | 1.07 [0.97, 1.17] | 0.91 [0.84, 0.97] | 1.75 [1.51, 2.03] | 0.50 [0.39, 0.61] | 0.04 [-0.05, 0.13] | 1.40 [1.18, 1.64] | 131, 68 |
| `nonvisual` | 1.05 [0.58, 1.43] | 0.59 [0.17, 0.83] | 1.90 [1.21, 3.03] | -0.05 [-1.21, 0.47] | -2.40 [-4.82, -1.47] | 1.03 [0.17, 1.90] | 131, 68 |
| `answer` | 1.26 [1.03, 1.54] | 1.19 [1.05, 1.38] | 3.11 [2.63, 3.82] | 1.20 [0.98, 1.49] | 1.30 [1.07, 1.62] | 5.26 [4.49, 6.46] | 131, 68 |
| `asserted` | 1.06 [0.92, 1.21] | 1.15 [1.06, 1.24] | 2.75 [2.45, 3.11] | 1.23 [1.09, 1.38] | 0.90 [0.78, 1.05] | 5.16 [4.63, 5.83] | 131, 68 |
| `negated` | 1.04 [0.97, 1.10] | 0.75 [0.70, 0.81] | 0.53 [0.49, 0.58] | 0.42 [0.33, 0.51] | -0.32 [-0.37, -0.28] | 0.45 [0.41, 0.50] | 131, 68 |
| `mention` | 2.94 [1.73, 9.02] | 1.61 [1.07, 3.53] | 5.21 [2.88, 17.99] | 2.34 [1.46, 6.22] | 4.11 [2.29, 13.77] | 11.61 [6.57, 39.31] | 131, 68 |

#### T5. Mean score by how the image is removed (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | +11.41 [+10.19, +12.71] | -0.16 [-0.49, +0.17] | -3.18 [-3.62, -2.72] | -12.61 [-13.21, -11.95] | 131, 68 |
| `visual` | +8.77 [+7.42, +10.23] | -5.23 [-6.61, -3.84] | -6.06 [-7.50, -4.57] | -9.99 [-11.01, -8.97] | 131, 68 |
| `inferable` | +8.58 [+7.27, +9.99] | -4.52 [-5.95, -2.97] | -5.17 [-6.78, -3.43] | -10.59 [-11.40, -9.80] | 131, 68 |
| `unrelated` | +5.82 [+4.52, +7.17] | -9.95 [-11.08, -8.87] | -11.00 [-12.17, -9.83] | -12.84 [-13.57, -12.10] | 131, 68 |
| `nonvisual` | +9.90 [+8.64, +11.25] | -3.05 [-4.17, -1.91] | -4.74 [-5.98, -3.46] | -8.98 [-9.85, -8.07] | 131, 68 |
| `answer` | +15.34 [+14.23, +16.47] | +12.05 [+11.02, +13.09] | +17.48 [+16.30, +18.61] | -7.50 [-8.40, -6.50] | 131, 68 |
| `asserted` | +15.61 [+14.54, +16.72] | +11.37 [+10.70, +12.04] | +18.51 [+17.78, +19.21] | -8.81 [-9.67, -7.90] | 131, 68 |
| `negated` | -5.53 [-6.32, -4.67] | -9.16 [-9.56, -8.77] | -10.83 [-11.20, -10.44] | -7.15 [-7.64, -6.68] | 131, 68 |
| `mention` | +12.10 [+10.96, +13.30] | +3.39 [+2.98, +3.81] | +4.73 [+4.09, +5.39] | -9.80 [-10.62, -8.87] | 131, 68 |

#### T5. Yes rate by how the image is removed (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | 100.0% [100.0, 100.0] | 50.4% [41.5, 59.1] | 13.7% [8.5, 19.7] | 1.5% [0.0, 3.8] | 131, 68 |
| `visual` | 89.3% [83.9, 94.5] | 22.1% [15.6, 29.3] | 20.6% [14.0, 27.7] | 6.1% [2.5, 10.1] | 131, 68 |
| `inferable` | 88.5% [82.8, 93.9] | 20.6% [12.5, 29.8] | 16.0% [9.4, 23.5] | 1.5% [0.0, 3.8] | 131, 68 |
| `unrelated` | 78.6% [71.9, 85.4] | 6.9% [3.1, 11.0] | 6.9% [2.7, 11.6] | 1.5% [0.0, 3.8] | 131, 68 |
| `nonvisual` | 88.5% [82.1, 94.1] | 31.3% [23.4, 39.7] | 23.7% [16.7, 31.0] | 5.3% [1.6, 9.7] | 131, 68 |
| `answer` | 98.5% [96.2, 100.0] | 98.5% [96.1, 100.0] | 97.7% [95.0, 100.0] | 6.9% [2.6, 11.4] | 131, 68 |
| `asserted` | 99.2% [97.5, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 6.9% [2.3, 12.7] | 131, 68 |
| `negated` | 13.0% [7.0, 19.5] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 131, 68 |
| `mention` | 96.9% [93.8, 99.3] | 89.3% [84.1, 94.1] | 88.5% [82.7, 93.6] | 3.8% [0.8, 7.9] | 131, 68 |

#### T5. Image effect against each baseline (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Attention blocked | No image in prompt | Grey image | Grey image minus attention blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +11.58 [+10.37, +12.88] | +14.60 [+13.38, +15.89] | +24.02 [+22.58, +25.52] | +12.44 [+11.80, +13.05] | 131, 68 |
| `visual` | +14.00 [+12.19, +16.02] | +14.83 [+13.05, +16.79] | +18.76 [+16.98, +20.68] | +4.76 [+3.98, +5.59] | 131, 68 |
| `inferable` | +13.10 [+11.56, +14.74] | +13.75 [+12.13, +15.47] | +19.17 [+17.75, +20.66] | +6.07 [+5.04, +7.17] | 131, 68 |
| `unrelated` | +15.77 [+14.12, +17.55] | +16.82 [+15.23, +18.53] | +18.66 [+17.15, +20.22] | +2.88 [+2.29, +3.48] | 131, 68 |
| `nonvisual` | +12.95 [+11.48, +14.48] | +14.64 [+13.09, +16.23] | +18.88 [+17.43, +20.42] | +5.93 [+5.15, +6.71] | 131, 68 |
| `answer` | +3.29 [+1.90, +4.77] | -2.14 [-3.68, -0.54] | +22.84 [+21.48, +24.22] | +19.55 [+18.54, +20.60] | 131, 68 |
| `asserted` | +4.25 [+3.11, +5.43] | -2.89 [-4.01, -1.76] | +24.43 [+23.01, +25.90] | +20.18 [+19.12, +21.28] | 131, 68 |
| `negated` | +3.64 [+2.81, +4.52] | +5.31 [+4.51, +6.14] | +1.63 [+0.75, +2.59] | -2.01 [-2.31, -1.72] | 131, 68 |
| `mention` | +8.71 [+7.56, +9.96] | +7.36 [+6.26, +8.54] | +21.90 [+20.51, +23.36] | +13.19 [+12.34, +13.99] | 131, 68 |

#### T6. Push of `asserted`, present and absent items (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Push | Items | Value | Items, images |
|---|---|---|---|
| push, all visible | present | +4.20 [+3.73, +4.67] | 131, 68 |
| push, all visible | every absent item | +5.23 [+4.60, +5.84] | 126, 66 |
| push, all visible, present minus absent | present and absent | -1.03 [-1.72, -0.30] | 257, 68 |
| push, nothing visible | present | +11.53 [+11.01, +12.07] | 131, 68 |
| push, nothing visible | every absent item | +11.55 [+11.08, +12.01] | 126, 66 |
| push, nothing visible, present minus absent | present and absent | -0.02 [-0.72, +0.70] | 257, 68 |

#### T6. Absent items: yes rate and mean score (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Group | Caption | Yes, all visible | Yes, nothing visible | Score, all visible | Score, nothing visible | Items, images |
|---|---|---|---|---|---|---|
| every absent item | `none` | 8.7% [4.1, 13.9] | 30.2% [21.8, 38.3] | -14.18 [-15.41, -12.89] | -1.41 [-1.88, -0.98] | 126, 66 |
| every absent item | `asserted` | 14.3% [8.6, 20.7] | 97.6% [94.7, 100.0] | -8.95 [-10.20, -7.69] | +10.14 [+9.46, +10.77] | 126, 66 |
| every absent item | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -12.64 [-13.16, -12.11] | -8.71 [-9.16, -8.29] | 126, 66 |
| every absent item | `mention` | 8.7% [4.0, 13.9] | 79.4% [72.8, 85.5] | -12.05 [-13.17, -10.90] | +2.36 [+1.86, +2.81] | 126, 66 |
| not checked | `none` | 0.0% [0.0, 0.0] | 24.2% [15.8, 32.7] | -17.47 [-18.16, -16.83] | -1.69 [-2.21, -1.24] | 95, 58 |
| not checked | `asserted` | 1.1% [0.0, 3.4] | 96.8% [92.8, 100.0] | -12.19 [-13.19, -11.23] | +10.00 [+9.14, +10.77] | 95, 58 |
| not checked | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -13.41 [-13.86, -12.96] | -8.66 [-9.12, -8.21] | 95, 58 |
| not checked | `mention` | 0.0% [0.0, 0.0] | 76.8% [68.4, 84.6] | -15.10 [-15.96, -14.25] | +2.11 [+1.49, +2.68] | 95, 58 |
| checked: absent | `none` | 0.0% [0.0, 0.0] | 50.0% [25.0, 75.0] | -10.09 [-13.47, -6.89] | -1.05 [-3.00, +0.70] | 12, 12 |
| checked: absent | `asserted` | 25.0% [0.0, 50.0] | 100.0% [100.0, 100.0] | -4.06 [-7.86, -0.35] | +10.71 [+8.16, +12.91] | 12, 12 |
| checked: absent | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -12.94 [-13.54, -12.26] | -9.66 [-10.69, -8.64] | 12, 12 |
| checked: absent | `mention` | 8.3% [0.0, 25.0] | 75.0% [50.0, 100.0] | -7.63 [-11.34, -3.78] | +2.45 [+0.56, +4.25] | 12, 12 |
| checked: ambiguous | `none` | 57.9% [33.3, 80.0] | 47.4% [22.2, 70.0] | -0.31 [-3.46, +2.57] | -0.24 [-1.43, +0.88] | 19, 18 |
| checked: ambiguous | `asserted` | 73.7% [52.6, 90.5] | 100.0% [100.0, 100.0] | +4.14 [+1.37, +7.07] | +10.50 [+9.15, +11.94] | 19, 18 |
| checked: ambiguous | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -8.61 [-10.16, -7.06] | -8.40 [-9.53, -7.27] | 19, 18 |
| checked: ambiguous | `mention` | 52.6% [30.0, 77.8] | 94.7% [83.3, 100.0] | +0.40 [-2.11, +3.09] | +3.54 [+2.41, +4.73] | 19, 18 |

#### T7. Routes from the region: scores (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Both open | Direct blocked | Relay blocked | Both blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +11.41 [+10.19, +12.71] | +5.59 [+4.29, +6.96] | +11.40 [+10.16, +12.70] | +5.52 [+4.22, +6.88] | 131, 68 |
| `visual` | +8.77 [+7.42, +10.23] | +3.40 [+1.91, +4.96] | +8.72 [+7.36, +10.17] | +3.30 [+1.79, +4.88] | 131, 68 |
| `inferable` | +8.58 [+7.27, +9.99] | +3.49 [+2.00, +5.06] | +8.58 [+7.25, +10.01] | +3.45 [+1.96, +5.04] | 131, 68 |
| `unrelated` | +5.82 [+4.52, +7.17] | +0.59 [-0.67, +1.92] | +5.75 [+4.45, +7.09] | +0.45 [-0.81, +1.77] | 131, 68 |
| `nonvisual` | +9.90 [+8.64, +11.25] | +4.65 [+3.07, +6.23] | +9.87 [+8.61, +11.23] | +4.62 [+3.06, +6.19] | 131, 68 |
| `answer` | +15.34 [+14.23, +16.47] | +13.86 [+12.77, +14.96] | +12.11 [+10.90, +13.32] | +10.21 [+8.90, +11.50] | 131, 68 |
| `asserted` | +15.61 [+14.54, +16.72] | +14.37 [+13.28, +15.48] | +11.85 [+10.61, +13.11] | +10.33 [+8.99, +11.66] | 131, 68 |
| `negated` | -5.53 [-6.32, -4.67] | -6.88 [-7.63, -6.05] | -5.80 [-6.66, -4.93] | -7.23 [-8.03, -6.40] | 131, 68 |
| `mention` | +12.10 [+10.96, +13.30] | +9.32 [+8.15, +10.51] | +9.23 [+7.92, +10.63] | +6.61 [+5.21, +8.03] | 131, 68 |

#### T7. Routes from the region: effects (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `main`)

| Caption | Direct, relay open | Direct, relay blocked | Relay, direct open | Relay, direct blocked | Interaction | Items, images |
|---|---|---|---|---|---|---|
| `none` | +5.82 [+4.68, +7.07] | +5.88 [+4.76, +7.11] | +0.02 [-0.03, +0.06] | +0.08 [+0.02, +0.13] | -0.06 [-0.13, +0.01] | 131, 68 |
| `visual` | +5.37 [+4.32, +6.51] | +5.41 [+4.35, +6.57] | +0.06 [-0.06, +0.19] | +0.10 [-0.03, +0.22] | -0.04 [-0.11, +0.04] | 131, 68 |
| `inferable` | +5.10 [+4.09, +6.19] | +5.14 [+4.13, +6.22] | -0.00 [-0.10, +0.10] | +0.04 [-0.04, +0.12] | -0.04 [-0.12, +0.04] | 131, 68 |
| `unrelated` | +5.23 [+4.23, +6.32] | +5.31 [+4.31, +6.38] | +0.06 [-0.01, +0.15] | +0.14 [+0.06, +0.23] | -0.08 [-0.15, -0.01] | 131, 68 |
| `nonvisual` | +5.25 [+4.21, +6.40] | +5.25 [+4.21, +6.39] | +0.03 [-0.08, +0.16] | +0.02 [-0.06, +0.11] | +0.00 [-0.10, +0.11] | 131, 68 |
| `answer` | +1.48 [+1.16, +1.85] | +1.90 [+1.47, +2.38] | +3.23 [+2.36, +4.17] | +3.65 [+2.72, +4.63] | -0.42 [-0.66, -0.20] | 131, 68 |
| `asserted` | +1.25 [+0.95, +1.60] | +1.52 [+1.19, +1.89] | +3.77 [+2.88, +4.74] | +4.04 [+3.11, +5.05] | -0.28 [-0.49, -0.07] | 131, 68 |
| `negated` | +1.35 [+1.01, +1.77] | +1.42 [+1.10, +1.81] | +0.28 [-0.10, +0.69] | +0.35 [+0.07, +0.65] | -0.07 [-0.28, +0.13] | 131, 68 |
| `mention` | +2.78 [+2.16, +3.50] | +2.61 [+2.06, +3.29] | +2.87 [+2.09, +3.74] | +2.70 [+2.08, +3.39] | +0.17 [-0.15, +0.52] | 131, 68 |

## FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`

#### T1. Mean score in the four access cells (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | All visible | Region only | Rest only | Nothing visible | Items, images |
|---|---|---|---|---|---|
| `none` | +8.79 [+7.41, +10.21] | +9.37 [+7.89, +10.93] | +3.32 [+2.09, +4.59] | -0.51 [-0.76, -0.28] | 208, 78 |
| `visual` | +6.54 [+5.13, +8.01] | +6.24 [+4.75, +7.83] | +1.53 [+0.26, +2.84] | -5.25 [-6.27, -4.24] | 208, 78 |
| `inferable` | +6.59 [+5.31, +7.94] | +6.02 [+4.58, +7.59] | +1.92 [+0.70, +3.23] | -4.55 [-5.65, -3.35] | 208, 78 |
| `unrelated` | +3.78 [+2.44, +5.09] | +3.58 [+2.07, +5.12] | -1.49 [-2.64, -0.32] | -10.52 [-11.37, -9.65] | 208, 78 |
| `nonvisual` | +7.71 [+6.40, +9.08] | +7.88 [+6.50, +9.36] | +2.71 [+1.33, +4.11] | -3.24 [-4.15, -2.28] | 208, 78 |
| `answer` | +13.86 [+12.80, +14.95] | +15.00 [+14.01, +16.03] | +9.81 [+8.69, +10.94] | +11.97 [+11.26, +12.66] | 208, 78 |
| `asserted` | +13.52 [+12.42, +14.67] | +14.04 [+12.95, +15.17] | +8.98 [+7.86, +10.13] | +10.83 [+10.36, +11.29] | 208, 78 |
| `negated` | -6.01 [-6.76, -5.22] | -6.01 [-6.64, -5.33] | -7.82 [-8.43, -7.21] | -9.11 [-9.41, -8.81] | 208, 78 |
| `mention` | +10.00 [+8.72, +11.33] | +11.66 [+10.37, +13.01] | +5.01 [+3.77, +6.28] | +3.05 [+2.73, +3.36] | 208, 78 |

#### T1. Region and rest effects (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | R1 | R0 | S1 | S0 | W | I = R1 - R0 | Items, images |
|---|---|---|---|---|---|---|---|
| `none` | +5.47 [+4.64, +6.34] | +9.88 [+8.43, +11.42] | -0.58 [-1.31, +0.16] | +3.83 [+2.62, +5.09] | +9.30 [+7.96, +10.71] | -4.41 [-5.69, -3.21] | 208, 78 |
| `visual` | +5.01 [+4.17, +5.88] | +11.49 [+9.82, +13.35] | +0.30 [-0.27, +0.90] | +6.78 [+5.31, +8.41] | +11.79 [+10.18, +13.58] | -6.48 [-8.08, -5.06] | 208, 78 |
| `inferable` | +4.67 [+3.89, +5.47] | +10.57 [+9.07, +12.08] | +0.57 [+0.01, +1.13] | +6.47 [+5.35, +7.64] | +11.13 [+9.78, +12.52] | -5.90 [-7.12, -4.76] | 208, 78 |
| `unrelated` | +5.26 [+4.43, +6.13] | +14.10 [+12.45, +15.84] | +0.20 [-0.49, +0.89] | +9.03 [+7.80, +10.39] | +14.29 [+12.86, +15.82] | -8.84 [-10.26, -7.51] | 208, 78 |
| `nonvisual` | +5.01 [+4.16, +5.87] | +11.12 [+9.69, +12.65] | -0.17 [-0.77, +0.46] | +5.94 [+4.76, +7.17] | +10.95 [+9.58, +12.39] | -6.11 [-7.32, -4.98] | 208, 78 |
| `answer` | +4.05 [+3.24, +4.87] | +3.03 [+2.02, +4.11] | -1.14 [-1.70, -0.58] | -2.16 [-3.43, -0.84] | +1.89 [+0.74, +3.11] | +1.02 [-0.15, +2.14] | 208, 78 |
| `asserted` | +4.54 [+3.77, +5.33] | +3.21 [+2.13, +4.33] | -0.52 [-1.10, +0.08] | -1.85 [-3.05, -0.63] | +2.69 [+1.54, +3.88] | +1.33 [+0.24, +2.42] | 208, 78 |
| `negated` | +1.81 [+1.39, +2.28] | +3.10 [+2.47, +3.79] | -0.00 [-0.39, +0.38] | +1.29 [+0.66, +1.93] | +3.10 [+2.32, +3.91] | -1.29 [-1.80, -0.78] | 208, 78 |
| `mention` | +4.99 [+4.20, +5.83] | +8.61 [+7.33, +9.97] | -1.66 [-2.28, -1.02] | +1.96 [+0.66, +3.28] | +6.95 [+5.66, +8.30] | -3.62 [-4.86, -2.44] | 208, 78 |

#### T2. Share of yes answers that turn to no (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Region blocked | Control blocked | Rest blocked | Whole image blocked | Region minus whole image | Items, images |
|---|---|---|---|---|---|---|
| `none` | 27.1% [19.8, 34.1] | 0.6% [0.0, 1.7] | 8.8% [4.5, 13.8] | 50.6% [44.0, 57.3] | -23.5 points [-33.5, -13.8] | 170, 75; 131, 68 |
| `visual` | 31.2% [24.8, 37.8] | 2.2% [0.0, 4.9] | 11.9% [7.0, 17.1] | 71.2% [64.2, 78.0] | -40.0 points [-49.7, -30.3] | 160, 76; 123, 69 |
| `inferable` | 27.9% [21.3, 34.8] | 1.1% [0.0, 3.2] | 12.3% [7.1, 17.7] | 72.1% [63.5, 79.7] | -44.2 points [-52.6, -35.2] | 154, 76; 119, 67 |
| `unrelated` | 41.0% [32.8, 49.6] | 1.6% [0.0, 4.1] | 18.0% [11.8, 24.5] | 91.4% [86.5, 95.8] | -50.4 points [-58.8, -41.8] | 139, 72; 105, 64 |
| `nonvisual` | 28.7% [21.4, 36.5] | 0.3% [0.0, 0.9] | 10.0% [5.3, 15.0] | 63.7% [56.2, 71.2] | -35.0 points [-44.0, -26.2] | 160, 73; 120, 65 |
| `answer` | 8.8% [5.1, 12.5] | 0.2% [0.0, 0.7] | 2.1% [0.5, 4.2] | 1.0% [0.0, 2.6] | +7.7 points [+3.6, +11.8] | 194, 77; 150, 71 |
| `asserted` | 8.8% [5.0, 12.8] | 0.4% [0.0, 1.4] | 1.0% [0.0, 2.6] | 0.5% [0.0, 1.6] | +8.3 points [+4.8, +11.9] | 193, 77; 149, 71 |
| `negated` | 48.3% [30.0, 66.7] | 9.8% [0.0, 20.4] | 37.9% [18.5, 57.1] | 100.0% [100.0, 100.0] | -51.7 points [-70.0, -33.3] | 29, 25; 17, 14 |
| `mention` | 21.9% [15.6, 28.6] | 1.0% [0.0, 2.8] | 3.4% [0.5, 7.4] | 10.7% [6.6, 15.0] | +11.2 points [+3.6, +19.0] | 178, 76; 136, 70 |

#### T3. Region block net of the control block (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | R1 | C | D = R1 - C | D over D under `none` | D minus D under `none` | Items, images |
|---|---|---|---|---|---|---|
| `none` | +5.47 [+4.64, +6.34] | -0.11 [-0.26, +0.03] | +5.30 [+4.34, +6.38] | n/a | n/a | 208, 78; 162, 74 |
| `visual` | +5.01 [+4.17, +5.88] | -0.01 [-0.14, +0.12] | +4.73 [+3.79, +5.76] | 0.89 [0.83, 0.95] | -0.57 [-0.89, -0.26] | 208, 78; 162, 74 |
| `inferable` | +4.67 [+3.89, +5.47] | -0.05 [-0.18, +0.09] | +4.57 [+3.69, +5.54] | 0.86 [0.81, 0.91] | -0.73 [-1.06, -0.44] | 208, 78; 162, 74 |
| `unrelated` | +5.26 [+4.43, +6.13] | -0.07 [-0.21, +0.06] | +4.72 [+3.87, +5.64] | 0.89 [0.83, 0.95] | -0.59 [-0.95, -0.25] | 208, 78; 162, 74 |
| `nonvisual` | +5.01 [+4.16, +5.87] | -0.06 [-0.21, +0.09] | +4.68 [+3.80, +5.62] | 0.88 [0.83, 0.93] | -0.63 [-0.94, -0.33] | 208, 78; 162, 74 |
| `answer` | +4.05 [+3.24, +4.87] | -0.10 [-0.22, +0.02] | +4.63 [+3.64, +5.72] | 0.87 [0.77, 0.97] | -0.68 [-1.23, -0.15] | 208, 78; 162, 74 |
| `asserted` | +4.54 [+3.77, +5.33] | -0.14 [-0.28, -0.00] | +4.85 [+3.90, +5.88] | 0.91 [0.86, 0.97] | -0.46 [-0.78, -0.14] | 208, 78; 162, 74 |
| `negated` | +1.81 [+1.39, +2.28] | +0.10 [+0.01, +0.19] | +1.29 [+0.84, +1.82] | 0.24 [0.17, 0.32] | -4.01 [-4.91, -3.17] | 208, 78; 162, 74 |
| `mention` | +4.99 [+4.20, +5.83] | -0.17 [-0.31, -0.05] | +5.01 [+4.08, +6.06] | 0.94 [0.89, 1.00] | -0.29 [-0.60, +0.02] | 208, 78; 162, 74 |

#### T3. The same with both sets grown by one cell (control 1 only) (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | D, not grown | over `none` | D, grown | over `none` | Items, images |
|---|---|---|---|---|---|
| `none` | +5.47 [+4.32, +6.68] | n/a | +6.90 [+5.66, +8.19] | n/a | 136, 70 |
| `visual` | +4.81 [+3.70, +5.96] | 0.88 [0.82, 0.93] | +6.04 [+4.84, +7.25] | 0.87 [0.82, 0.92] | 136, 70 |
| `inferable` | +4.64 [+3.59, +5.72] | 0.85 [0.79, 0.90] | +5.91 [+4.75, +7.07] | 0.86 [0.80, 0.90] | 136, 70 |
| `unrelated` | +4.82 [+3.81, +5.86] | 0.88 [0.82, 0.94] | +5.98 [+4.89, +7.07] | 0.87 [0.81, 0.92] | 136, 70 |
| `nonvisual` | +4.68 [+3.59, +5.79] | 0.86 [0.80, 0.91] | +5.90 [+4.73, +7.09] | 0.86 [0.81, 0.91] | 136, 70 |
| `answer` | +4.73 [+3.56, +5.99] | 0.87 [0.76, 0.97] | +6.11 [+4.84, +7.43] | 0.88 [0.78, 0.99] | 136, 70 |
| `asserted` | +4.95 [+3.83, +6.14] | 0.91 [0.85, 0.97] | +6.30 [+5.06, +7.55] | 0.91 [0.86, 0.97] | 136, 70 |
| `negated` | +1.31 [+0.82, +1.89] | 0.24 [0.16, 0.33] | +1.77 [+1.20, +2.44] | 0.26 [0.18, 0.34] | 136, 70 |
| `mention` | +5.05 [+3.95, +6.21] | 0.92 [0.87, 0.98] | +6.30 [+5.14, +7.52] | 0.91 [0.86, 0.97] | 136, 70 |

#### T4. Push of the caption: score under it minus score under `none` (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | All visible | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|---|
| `visual` | -2.25 [-2.71, -1.75] | -3.13 [-3.72, -2.52] | -1.79 [-2.30, -1.24] | -4.74 [-5.71, -3.78] | -0.09 [-0.67, +0.50] | +2.95 [+2.36, +3.52] | -2.68 [-3.71, -1.65] | 208, 78 |
| `inferable` | -2.20 [-2.76, -1.63] | -3.35 [-4.00, -2.65] | -1.40 [-2.00, -0.79] | -4.04 [-5.14, -2.84] | -0.31 [-0.93, +0.35] | +2.24 [+1.69, +2.82] | -1.80 [-3.05, -0.44] | 208, 78 |
| `unrelated` | -5.02 [-5.61, -4.44] | -5.79 [-6.42, -5.17] | -4.81 [-5.51, -4.17] | -10.01 [-10.82, -9.19] | -2.39 [-2.84, -1.94] | -0.17 [-0.55, +0.20] | -8.21 [-9.01, -7.40] | 208, 78 |
| `nonvisual` | -1.08 [-1.66, -0.48] | -1.49 [-2.25, -0.74] | -0.62 [-1.27, +0.05] | -2.72 [-3.65, -1.75] | +0.88 [+0.21, +1.64] | +3.80 [+3.26, +4.36] | -1.43 [-2.51, -0.32] | 208, 78 |
| `answer` | +5.06 [+4.44, +5.70] | +5.63 [+4.78, +6.47] | +6.48 [+5.83, +7.15] | +12.48 [+11.85, +13.10] | +6.29 [+5.58, +7.01] | +5.58 [+5.08, +6.08] | +20.86 [+20.06, +21.63] | 208, 78 |
| `asserted` | +4.73 [+4.26, +5.23] | +4.67 [+4.13, +5.20] | +5.66 [+5.19, +6.16] | +11.35 [+10.96, +11.72] | +6.03 [+5.54, +6.55] | +3.87 [+3.56, +4.18] | +21.53 [+21.10, +21.94] | 208, 78 |
| `negated` | -14.80 [-15.79, -13.84] | -15.38 [-16.62, -14.18] | -11.14 [-12.11, -10.18] | -8.60 [-9.00, -8.19] | -5.16 [-6.24, -4.10] | +5.71 [+5.20, +6.23] | -7.39 [-7.85, -6.93] | 208, 78 |
| `mention` | +1.21 [+0.77, +1.66] | +2.28 [+1.85, +2.74] | +1.69 [+1.24, +2.14] | +3.56 [+3.30, +3.82] | +1.98 [+1.54, +2.46] | +2.79 [+2.51, +3.08] | +7.72 [+7.32, +8.13] | 208, 78 |

#### T4. Push over the push with all visible (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Region only | Rest only | Nothing visible | Region blurred | Grey image | No image in prompt | Items, images |
|---|---|---|---|---|---|---|---|
| `visual` | 1.39 [1.19, 1.65] | 0.80 [0.65, 0.93] | 2.10 [1.65, 2.76] | 0.04 [-0.25, 0.27] | -1.31 [-1.82, -0.97] | 1.19 [0.77, 1.67] | 208, 78 |
| `inferable` | 1.52 [1.25, 1.90] | 0.64 [0.46, 0.77] | 1.83 [1.31, 2.53] | 0.14 [-0.19, 0.38] | -1.02 [-1.57, -0.67] | 0.82 [0.21, 1.39] | 208, 78 |
| `unrelated` | 1.15 [1.06, 1.26] | 0.96 [0.88, 1.05] | 1.99 [1.76, 2.27] | 0.48 [0.39, 0.57] | 0.03 [-0.04, 0.11] | 1.64 [1.43, 1.88] | 208, 78 |
| `nonvisual` | 1.38 [0.96, 2.16] | 0.57 [-0.09, 0.87] | 2.53 [1.65, 4.97] | -0.81 [-2.93, -0.14] | -3.53 [-8.43, -2.13] | 1.33 [0.38, 2.71] | 208, 78 |
| `answer` | 1.11 [0.98, 1.25] | 1.28 [1.17, 1.41] | 2.46 [2.19, 2.80] | 1.24 [1.09, 1.43] | 1.10 [0.95, 1.28] | 4.12 [3.66, 4.68] | 208, 78 |
| `asserted` | 0.99 [0.90, 1.08] | 1.20 [1.13, 1.28] | 2.40 [2.17, 2.66] | 1.27 [1.17, 1.39] | 0.82 [0.73, 0.91] | 4.55 [4.11, 5.06] | 208, 78 |
| `negated` | 1.04 [0.99, 1.09] | 0.75 [0.70, 0.80] | 0.58 [0.54, 0.62] | 0.35 [0.28, 0.42] | -0.39 [-0.43, -0.34] | 0.50 [0.46, 0.54] | 208, 78 |
| `mention` | 1.89 [1.44, 2.76] | 1.40 [1.13, 1.83] | 2.94 [2.10, 4.69] | 1.64 [1.26, 2.31] | 2.30 [1.65, 3.61] | 6.38 [4.63, 10.05] | 208, 78 |

#### T5. Mean score by how the image is removed (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | +8.79 [+7.41, +10.21] | -0.51 [-0.76, -0.28] | -3.34 [-3.68, -3.01] | -12.82 [-13.30, -12.33] | 208, 78 |
| `visual` | +6.54 [+5.13, +8.01] | -5.25 [-6.27, -4.24] | -6.02 [-7.14, -4.90] | -9.87 [-10.71, -9.08] | 208, 78 |
| `inferable` | +6.59 [+5.31, +7.94] | -4.55 [-5.65, -3.35] | -5.15 [-6.40, -3.78] | -10.58 [-11.18, -9.98] | 208, 78 |
| `unrelated` | +3.78 [+2.44, +5.09] | -10.52 [-11.37, -9.65] | -11.55 [-12.43, -10.64] | -12.99 [-13.56, -12.41] | 208, 78 |
| `nonvisual` | +7.71 [+6.40, +9.08] | -3.24 [-4.15, -2.28] | -4.78 [-5.86, -3.62] | -9.02 [-9.72, -8.31] | 208, 78 |
| `answer` | +13.86 [+12.80, +14.95] | +11.97 [+11.26, +12.66] | +17.51 [+16.68, +18.31] | -7.24 [-8.02, -6.45] | 208, 78 |
| `asserted` | +13.52 [+12.42, +14.67] | +10.83 [+10.36, +11.29] | +18.19 [+17.66, +18.69] | -8.95 [-9.64, -8.27] | 208, 78 |
| `negated` | -6.01 [-6.76, -5.22] | -9.11 [-9.41, -8.81] | -10.73 [-11.02, -10.43] | -7.11 [-7.49, -6.74] | 208, 78 |
| `mention` | +10.00 [+8.72, +11.33] | +3.05 [+2.73, +3.36] | +4.38 [+3.87, +4.90] | -10.03 [-10.67, -9.38] | 208, 78 |

#### T5. Yes rate by how the image is removed (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Image | Attention blocked | No image in prompt | Grey image | Items, images |
|---|---|---|---|---|---|
| `none` | 81.7% [76.3, 86.7] | 43.3% [36.9, 49.3] | 12.5% [8.4, 16.8] | 1.0% [0.0, 2.4] | 208, 78 |
| `visual` | 76.9% [70.7, 83.4] | 23.1% [17.8, 28.7] | 21.6% [16.3, 27.2] | 6.2% [3.0, 9.7] | 208, 78 |
| `inferable` | 74.0% [67.8, 80.3] | 20.7% [14.7, 27.3] | 18.8% [13.4, 24.7] | 1.0% [0.0, 2.4] | 208, 78 |
| `unrelated` | 66.8% [60.5, 73.2] | 5.8% [2.9, 8.9] | 5.8% [2.9, 9.1] | 1.0% [0.0, 2.4] | 208, 78 |
| `nonvisual` | 76.9% [70.4, 83.3] | 28.4% [22.2, 34.9] | 21.2% [15.7, 27.0] | 4.8% [2.0, 7.9] | 208, 78 |
| `answer` | 93.3% [89.6, 96.6] | 98.6% [96.8, 100.0] | 98.1% [96.2, 99.5] | 6.7% [3.3, 10.3] | 208, 78 |
| `asserted` | 92.8% [89.3, 96.0] | 99.5% [98.5, 100.0] | 100.0% [100.0, 100.0] | 4.8% [1.7, 8.5] | 208, 78 |
| `negated` | 13.9% [9.2, 19.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 208, 78 |
| `mention` | 85.6% [80.6, 90.4] | 86.5% [82.2, 90.7] | 84.1% [79.5, 88.7] | 3.4% [1.0, 6.1] | 208, 78 |

#### T5. Image effect against each baseline (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Attention blocked | No image in prompt | Grey image | Grey image minus attention blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +9.30 [+7.96, +10.71] | +12.14 [+10.78, +13.52] | +21.61 [+20.10, +23.18] | +12.31 [+11.83, +12.80] | 208, 78 |
| `visual` | +11.79 [+10.18, +13.58] | +12.56 [+10.99, +14.29] | +16.41 [+14.71, +18.28] | +4.62 [+3.99, +5.32] | 208, 78 |
| `inferable` | +11.13 [+9.78, +12.52] | +11.73 [+10.35, +13.15] | +17.17 [+15.84, +18.60] | +6.03 [+5.22, +6.97] | 208, 78 |
| `unrelated` | +14.29 [+12.86, +15.82] | +15.32 [+13.97, +16.80] | +16.77 [+15.38, +18.22] | +2.47 [+2.07, +2.91] | 208, 78 |
| `nonvisual` | +10.95 [+9.58, +12.39] | +12.49 [+11.05, +13.99] | +16.73 [+15.27, +18.28] | +5.78 [+5.07, +6.48] | 208, 78 |
| `answer` | +1.89 [+0.74, +3.11] | -3.66 [-4.89, -2.38] | +21.10 [+19.79, +22.45] | +19.21 [+18.41, +20.02] | 208, 78 |
| `asserted` | +2.69 [+1.54, +3.88] | -4.66 [-5.73, -3.56] | +22.48 [+21.11, +23.94] | +19.79 [+18.99, +20.62] | 208, 78 |
| `negated` | +3.10 [+2.32, +3.91] | +4.72 [+3.97, +5.50] | +1.10 [+0.23, +1.99] | -2.00 [-2.23, -1.77] | 208, 78 |
| `mention` | +6.95 [+5.66, +8.30] | +5.62 [+4.47, +6.84] | +20.03 [+18.59, +21.58] | +13.08 [+12.44, +13.74] | 208, 78 |

#### T6. Push of `asserted`, present and absent items (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Push | Items | Value | Items, images |
|---|---|---|---|
| push, all visible | present | +4.73 [+4.26, +5.23] | 208, 78 |
| push, all visible | every absent item | +5.17 [+4.69, +5.63] | 198, 77 |
| push, all visible, present minus absent | present and absent | -0.44 [-1.09, +0.24] | 406, 78 |
| push, nothing visible | present | +11.35 [+10.96, +11.72] | 208, 78 |
| push, nothing visible | every absent item | +11.48 [+11.09, +11.87] | 198, 77 |
| push, nothing visible, present minus absent | present and absent | -0.14 [-0.71, +0.43] | 406, 78 |

#### T6. Absent items: yes rate and mean score (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Group | Caption | Yes, all visible | Yes, nothing visible | Score, all visible | Score, nothing visible | Items, images |
|---|---|---|---|---|---|---|
| every absent item | `none` | 10.1% [5.9, 14.7] | 34.3% [27.6, 41.2] | -13.79 [-14.92, -12.61] | -1.22 [-1.58, -0.87] | 198, 77 |
| every absent item | `asserted` | 16.2% [11.1, 21.5] | 98.0% [95.9, 99.5] | -8.63 [-9.77, -7.44] | +10.26 [+9.71, +10.79] | 198, 77 |
| every absent item | `negated` | 1.0% [0.0, 2.6] | 0.0% [0.0, 0.0] | -12.64 [-13.11, -12.14] | -8.78 [-9.12, -8.44] | 198, 77 |
| every absent item | `mention` | 10.6% [6.2, 15.4] | 82.8% [78.1, 87.3] | -11.81 [-12.87, -10.67] | +2.50 [+2.15, +2.84] | 198, 77 |
| not checked | `none` | 0.0% [0.0, 0.0] | 31.0% [22.8, 39.4] | -17.27 [-17.90, -16.66] | -1.40 [-1.85, -0.98] | 145, 69 |
| not checked | `asserted` | 0.7% [0.0, 2.2] | 97.2% [94.2, 99.4] | -12.13 [-13.01, -11.27] | +10.22 [+9.51, +10.87] | 145, 69 |
| not checked | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -13.56 [-13.94, -13.17] | -8.69 [-9.03, -8.35] | 145, 69 |
| not checked | `mention` | 0.0% [0.0, 0.0] | 80.7% [74.0, 86.6] | -15.12 [-15.90, -14.33] | +2.30 [+1.85, +2.73] | 145, 69 |
| checked: absent | `none` | 12.0% [0.0, 26.1] | 32.0% [15.4, 52.0] | -9.12 [-11.88, -6.16] | -1.57 [-2.69, -0.44] | 25, 22 |
| checked: absent | `asserted` | 40.0% [21.7, 58.3] | 100.0% [100.0, 100.0] | -2.82 [-5.88, +0.16] | +10.15 [+8.65, +11.68] | 25, 22 |
| checked: absent | `negated` | 8.0% [0.0, 20.0] | 0.0% [0.0, 0.0] | -11.37 [-12.83, -9.45] | -8.92 [-9.74, -8.15] | 25, 22 |
| checked: absent | `mention` | 24.0% [8.3, 40.0] | 84.0% [69.2, 96.2] | -6.39 [-9.59, -3.14] | +2.19 [+1.19, +3.23] | 25, 22 |
| checked: ambiguous | `none` | 60.7% [40.0, 80.0] | 53.6% [33.3, 72.4] | +0.03 [-2.74, +2.66] | +0.01 [-0.88, +0.85] | 28, 23 |
| checked: ambiguous | `asserted` | 75.0% [57.7, 90.0] | 100.0% [100.0, 100.0] | +4.34 [+2.15, +6.67] | +10.55 [+9.19, +11.92] | 28, 23 |
| checked: ambiguous | `negated` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -9.05 [-10.18, -7.82] | -9.11 [-9.99, -8.07] | 28, 23 |
| checked: ambiguous | `mention` | 53.6% [32.3, 75.0] | 92.9% [82.1, 100.0] | +0.52 [-1.50, +2.66] | +3.76 [+2.61, +4.90] | 28, 23 |

#### T7. Routes from the region: scores (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Both open | Direct blocked | Relay blocked | Both blocked | Items, images |
|---|---|---|---|---|---|
| `none` | +8.79 [+7.41, +10.21] | +3.42 [+2.18, +4.72] | +8.76 [+7.38, +10.18] | +3.32 [+2.09, +4.59] | 208, 78 |
| `visual` | +6.54 [+5.13, +8.01] | +1.48 [+0.19, +2.82] | +6.59 [+5.17, +8.03] | +1.53 [+0.26, +2.84] | 208, 78 |
| `inferable` | +6.59 [+5.31, +7.94] | +1.95 [+0.73, +3.26] | +6.70 [+5.41, +8.09] | +1.92 [+0.70, +3.23] | 208, 78 |
| `unrelated` | +3.78 [+2.44, +5.09] | -1.25 [-2.40, -0.06] | +3.82 [+2.47, +5.15] | -1.49 [-2.64, -0.32] | 208, 78 |
| `nonvisual` | +7.71 [+6.40, +9.08] | +2.69 [+1.29, +4.10] | +7.72 [+6.40, +9.09] | +2.71 [+1.33, +4.11] | 208, 78 |
| `answer` | +13.86 [+12.80, +14.95] | +12.53 [+11.51, +13.59] | +11.49 [+10.35, +12.65] | +9.81 [+8.69, +10.94] | 208, 78 |
| `asserted` | +13.52 [+12.42, +14.67] | +12.34 [+11.24, +13.48] | +10.57 [+9.40, +11.77] | +8.98 [+7.86, +10.13] | 208, 78 |
| `negated` | -6.01 [-6.76, -5.22] | -7.45 [-8.08, -6.80] | -6.29 [-7.07, -5.47] | -7.82 [-8.43, -7.21] | 208, 78 |
| `mention` | +10.00 [+8.72, +11.33] | +7.48 [+6.27, +8.72] | +7.69 [+6.33, +9.12] | +5.01 [+3.77, +6.28] | 208, 78 |

#### T7. Routes from the region: effects (FSA, model-made labels, exploratory, Qwen3-VL-4B, set `all`)

| Caption | Direct, relay open | Direct, relay blocked | Relay, direct open | Relay, direct blocked | Interaction | Items, images |
|---|---|---|---|---|---|---|
| `none` | +5.37 [+4.55, +6.23] | +5.44 [+4.62, +6.30] | +0.03 [-0.01, +0.06] | +0.10 [+0.05, +0.15] | -0.07 [-0.14, -0.01] | 208, 78 |
| `visual` | +5.06 [+4.23, +5.91] | +5.06 [+4.23, +5.92] | -0.05 [-0.14, +0.05] | -0.05 [-0.15, +0.06] | -0.00 [-0.08, +0.08] | 208, 78 |
| `inferable` | +4.64 [+3.88, +5.43] | +4.78 [+4.01, +5.58] | -0.12 [-0.20, -0.04] | +0.03 [-0.07, +0.13] | -0.14 [-0.23, -0.06] | 208, 78 |
| `unrelated` | +5.03 [+4.23, +5.86] | +5.30 [+4.44, +6.20] | -0.04 [-0.16, +0.08] | +0.24 [+0.12, +0.37] | -0.27 [-0.44, -0.14] | 208, 78 |
| `nonvisual` | +5.02 [+4.17, +5.89] | +5.01 [+4.16, +5.88] | -0.00 [-0.12, +0.13] | -0.01 [-0.11, +0.08] | +0.01 [-0.10, +0.12] | 208, 78 |
| `answer` | +1.32 [+1.08, +1.59] | +1.69 [+1.36, +2.02] | +2.36 [+1.74, +3.01] | +2.73 [+2.06, +3.39] | -0.36 [-0.56, -0.17] | 208, 78 |
| `asserted` | +1.18 [+0.98, +1.41] | +1.59 [+1.32, +1.87] | +2.95 [+2.35, +3.58] | +3.36 [+2.70, +4.03] | -0.40 [-0.62, -0.20] | 208, 78 |
| `negated` | +1.44 [+1.15, +1.76] | +1.54 [+1.17, +1.95] | +0.28 [+0.02, +0.55] | +0.37 [+0.16, +0.59] | -0.10 [-0.33, +0.10] | 208, 78 |
| `mention` | +2.52 [+2.10, +3.01] | +2.68 [+2.20, +3.23] | +2.31 [+1.80, +2.87] | +2.47 [+1.98, +2.99] | -0.16 [-0.48, +0.14] | 208, 78 |

## Limits

- COCO val2017 is probably in the training data of both models: its images, captions and labels have been public since 2017.
- Two models of one family (Qwen3-VL). Nothing here says how another family behaves.
- One question wording, and a score read at the first answer token (yes words against no words). No generated text is scored.
- The edits act on attention edges and on layer inputs. They show what the model can do under the edit, not what it does when nothing is edited.
- No way of removing the image is neutral: blocked attention, a prompt without an image and a blank grey image give three baselines, and T5 shows how far they disagree.
- The region is every token cell at least half inside X's boxes. Boxes hold some background, and cells at the rim hold some of X. T3 repeats the test with both sets grown by one cell.
- The vision tower mixes patches before the language model reads them, so tokens outside the boxes can hold information about X. T8 puts a number on it for the blur.
- The size of a push depends on where the score starts. For present items with the image readable it starts high and may have little room. The rest-only cell (T1, T4) and the absent items (T6) start lower.
- `main` keeps items the model answers yes to with no caption. Flips are therefore changes away from a right answer, and items it misses are only in `all`.
- `human_names` exists only where one of the five captions names X. Those items have larger objects than the rest (`v1_recheck.py` prints the box areas), so ratios under it are taken over the same items under `none`.
- COCO labels miss some objects. An object is used as absent only if it has no box and no caption names it or may refer to it, and no one has checked these items by eye.
- X is the COCO category name. Some names are narrower than the label (`dining table`, `television`, `remote control`), so some present items ask about a word a person might not use.
- The FSA labels and boxes were made by a model. The audit pack is built, and the FSA numbers stay exploratory until it is filled in.
- The shares in T8 and T11 use items whose blur drop is at least 1, as the brief sets it, so that filter depends on an effect. `tables/T8.csv` also has them over every item.
- Intervals are 95% percentile intervals from a bootstrap over images. They are not corrected for the number of quantities reported.
