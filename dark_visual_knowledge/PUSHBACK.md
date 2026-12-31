# Push-back components

Status (2026-12-30): all five models are done. Most of the old push-back effects do not stay with milder changes, and the one
"CIRCUIT" verdict is not reliable (results: section 8; exploratory analysis: section 9).

## 1. What it tests

When a caption falsely says "There is a X.", some parts of the network work against it: if they are switched off, the
model moves toward "yes", and more so with the false caption than without a caption (`RESULTS.md` sections 10, 14e,
18a, 18d, 18e). This experiment asks four questions.

1. **Is the effect real?** The old test set the output of a part to zero, which is a strong change. Does the effect
   stay with milder changes?
2. **Which units do it?** A few neurons or heads, or many?
3. **What feeds them?** Does the part get "X is absent" from the image, "the caption says X" from the caption, or both?
4. **How do the models differ?**

### Terms

| term | meaning |
|---|---|
| L | answer score, log-odds of yes against no. L > 0 is "yes" |
| part | the MLPs or the attention blocks of some layers together, for example `mlp:29-35` |
| check | rise of L when the part is changed under the false caption, minus the rise without a caption (X absent). Above 0 = the part pushes back |
| suffix | the question and the end of the chat template, up to the answer slot. All edits are at these positions only |
| unit | one MLP neuron (one input of `down_proj`), or one attention head |
| borrowed, blurred, present | X comes from another photo; the boxes of X are blurred; X is in the photo |

### Parts

Candidates go on to questions 2 and 3 if they pass question 1. Comparison parts are only switched off.

| model | candidates | comparison |
|---|---|---|
| Gemma-4-12B | `mlp:29-35` | `mlp:24-28`, `mlp:36-43` |
| Gemma-4-E4B | `attn:24`, `attn:29`, `mlp:25-31` | `mlp:21-24`, `attn:25-31` |
| Qwen3-VL-8B | `mlp:18-21`, `attn:18-21` | `mlp:22-26` |
| Qwen3-VL-4B | `mlp:24` | `mlp:18-21`, `mlp:22-26`, `attn:18-21` |
| InternVL3-8B | `attn:17` | `mlp:14-16`, `mlp:17-20` |

Groups were never tested in Gemma-4-E4B. Its groups are those of Gemma-4-12B at the same relative depth.

## 2. How to run

Run everything on the cluster, from `dark_visual_knowledge/`, on the login node.

**Step 1: smoke job.** One GPU job runs every stage on a few cases, in a separate folder. Do this for each model first.

```
bash slurm/pushback_submit.sh Qwen/Qwen3-VL-8B-Instruct smoke
grep -h "SMOKE" logs/pushback-*-smoke-*.out | tail -1       # must be: PUSHBACK_SMOKE OK <model>: all stages ran
```

**Step 2: the full run.** One command for each model submits all stages. Each stage waits for the ones before it.

```
bash slurm/pushback_submit.sh Qwen/Qwen3-VL-8B-Instruct
bash slurm/pushback_submit.sh google/gemma-4-12B-it
bash slurm/pushback_submit.sh google/gemma-4-E4B-it
bash slurm/pushback_submit.sh Qwen/Qwen3-VL-4B-Instruct
bash slurm/pushback_submit.sh OpenGVLab/InternVL3-8B-hf        # slow: long image sequences
```

**Step 3: the table of all models**, when all reports are done:

```
sbatch --job-name=pushback-compare slurm/cpu_py.sh scripts/analyze_pushback.py --stage compare
```

| stage | jobs | script | what it does |
|---|---|---|---|
| means | 1 GPU | `pushback_ablate.py` | mean output of each part on train photos |
| check | 1 GPU | `pushback_ablate.py` | tests the edit code against known answers |
| ablate | 2 GPU | `pushback_ablate.py` | question 1, on val and test photos |
| gate | 1 CPU | `analyze_pushback.py` | which candidates go on: `parts.json` |
| attr, swap | 1 + 1 GPU | `neuron_attr.py` | question 2: score all units on train, test the best ones on test |
| blocks, heads, final | 1 + 1 + 1 GPU | `path_patch.py` | question 3: search on val, then the chosen senders on test |
| report | 1 CPU | `analyze_pushback.py` | tables and the verdict for each part |

`scripts/pushback_lib.py` has the shared code. The scripts also use `scripts/gated_lib.py` (file helpers) and
`internals/v1_data.py` (caption texts). The submit script sets eager attention, which all GPU stages need.

**Inputs that must exist:** `data/units.jsonl`, the original photos, and the model weights in the Hugging Face cache
(InternVL: `runs/hf_hub`). The jobs run offline. `runs/<model>/latecheck/` is used to compare with the old numbers if it
is there.

**Time.** There is no measured time for this code. The smoke log prints the speed of each stage (`cases/s`), so the full
time can be computed from it: the numbers of cases are in sections 3 to 5. The time limit is 5 hours for each GPU job
(InternVL: 10).

**How to see that it worked.** Each log ends with one `OK` or `FAILED` line, except after a crash or a time limit:

```
grep -hE "(PUSHBACK_ABLATE|NEURON_ATTR|PATH_PATCH|ANALYZE_PUSHBACK) (OK|FAILED)" logs/pushback-*.out
```

**After a failure or a time limit**

- Name the stages that are left, for example `bash slurm/pushback_submit.sh google/gemma-4-12B-it swap blocks heads final report`.
  Finished cases are skipped. `attr` continues with the next part, not in the middle of a part.
- Do not submit a stage while an older job of the same stage still runs.
- If `check` fails, stop and send its log.
- If memory runs out, set `BS=4` in `slurm/pushback_submit.sh` and submit the stage again.
- "No part passed the gate" is a result, not an error: the later stages then end at once with `OK`.
- To start a model again from nothing, move `runs/<model>/pushback/` away.

## 3. Question 1: is the effect real?

All val and test photos, all three kinds. Each part is changed in three ways:

| mode | the output of the part becomes | note |
|---|---|---|
| zero | 0 | the old test |
| mean | its mean over train cases, at the same type of position | 100 train cases of each kind; {absent, present} x {no caption, false or true caption} have equal weight |
| twin | its output in the run without a caption, same photo and question | measures only the part's response to the caption |

A position type is: a token before X (counted from the start), a token of X, or a token after X (counted from the end).
The twin swap changes nothing without a caption, so its check is the change under the caption.

Also reported: the check for present X, for each kind, and without questionable labels; and how many correct "no" answers
become "yes", with and without the caption, on the same questions.

## 4. Question 2: which units?

**Score.** For each unit: (caption-free activation - captioned activation) x gradient of L, integrated in four steps
between the two. It estimates how much L rises if this unit alone gets its caption-free value. A positive score means that
the unit's response to the caption lowers L. A high activation alone is not counted as evidence.

Scores come from train photos: 75 borrowed, 75 blurred and 150 present cases. Two rankings:

- `conflict` (main): mean score with X absent minus mean score with X present. This keeps units that react when caption and
  image disagree, not units that react to every caption.
- `check`: mean score with X absent.

**Test.** On test photos (100 cases of each kind at most), the top k units get their caption-free values: k = 1, 4, 16, 64,
256, 1024 and 5% for neurons; 1, 2, 4, 8, 16 and 5% for heads. *Recovered* is the effect divided by the effect of all units
together, which equals the twin swap of question 1.

**Controls.**

- Three sets of random units, as many as the top 5%, from the same layers and with a similar mean activation.
- Other captions: "There is no X.", "The question is about a X." and "This is a photo.".
- Direct effect on the answer: what a unit writes straight to the yes-no direction. It has no common scale with L, so use it
  only to compare units (`results/<part>_top_units.csv`).

## 5. Question 3: what feeds them?

**Path patching.** The clean run has X blurred and the caption "There is a X.". A donor run changes one thing:

| donor | change | signal |
|---|---|---|
| image | the photo is not blurred, so X is present | what the image says |
| caption | no caption | what the caption says |
| mention | "The question is about a X." | the claim, not only the name of X |

A sender is an earlier attention block, MLP or head. The change of its output (donor minus clean) is added **only to what
the part reads**. Everything else stays as in the clean run. The result is the change of L.

1. `blocks`: all earlier blocks, 60 val cases.
2. `heads`: all heads of the 3 strongest attention blocks for each donor, 40 val cases.
3. `final`: on the blurred test cases (130 at most): the 4 strongest blocks alone and together, the 8 strongest heads
   together, and three random sets of 8 other heads from the same layers.

**Edge test.** Attention weights alone are not evidence. So the 8 heads are cut from the caption, the image or X in the
question, and the change of their output is sent only to the part.

**Attention parts.** Their own attention to the caption, the image and X is also cut directly, with and without the caption.

## 6. Limits and predictions

### Limits

- Use the check, not the share of "no" that becomes "yes". A false caption already brings L close to 0, so any general
  shift changes more answers there.
- The unit scores are an approximation. The swap on test photos is the evidence. The `check` job prints the sum of the
  scores next to the real effect, and warns if they are far apart.
- Heads of Gemma pass through a norm. Its scale is kept fixed when one head changes, so head effects are approximate.
- In Gemma-4-E4B, attention layers 24 to 41 take keys and values from earlier layers. What a sender adds to the input
  of `attn:24` or `attn:29` can change only their queries. A small path effect there does not show that a sender is not
  used. The cut edges of the part itself do not have this problem.
- The senders inside a part are left out. An MLP of layer 30 also reads the MLP of layer 29, but that is the same part.
- The older Qwen and InternVL runs used SDPA attention. These runs use eager attention, so small differences are expected.
- Five models cannot show if size, architecture or training data causes a difference. The comparison only describes.
- Sparse autoencoders are not used.

### Predictions

- The check stays above 0 with mean ablation, but it is smaller than with zero ablation.
- The effect is spread over hundreds of neurons: the top 16 recover less than a quarter of it.
- The image signal arrives mainly through heads that attend to X in the question, not to the image directly.

## 7. How to read the results

In `runs/<model>/pushback/`:

| file | content |
|---|---|
| `ablate_summary.csv` | question 1: one row for each split, part and mode. `check` and `check_present` have CIs (`_lo`, `_hi`) |
| `parts.json` | the candidates that passed, and those that were dropped |
| `results/summary.json` | for each part: verdict, number of units for half of the effect, top senders, checks on test |
| `results/<part>_units.csv` | question 2: `effect` and `recovered` for each set of units |
| `results/<part>_captions.csv` | the same swap under the other captions |
| `results/<part>_top_units.csv` | the 50 best units on train: score, direct effect and mean activation |
| `results/<part>_positions.csv` | sum of the scores at the answer slot, at X, before X and after X (train) |
| `results/<part>_paths.csv` | question 3: `effect` of each sender, and its share of all senders together. `edge-` rows are the edge tests |
| `results/<part>_own_edges.csv` | attention parts only: their own edges cut |
| `results/<part>_attention.csv` | where the chosen heads look, from the answer slot (`last`) and from X (`x`) |

`runs/pushback_compare.csv` has one row for each model and part. The log of each analysis job prints the same tables.

## 8. Results (2026-12-30)

DJ ran the jobs on 2026-12-29 and 2026-12-30. Full tables: `RESULTS.md` section 29. Data: `results_data/pushback/`. Run log:
`LOG.md`. All numbers are from test photos, with 95% CIs.

### Question 1: is the effect real?

Check of the eight candidates and the best comparison part. Bold = above 0.

| model | part | zero (old test) | mean | twin | goes on |
|---|---|---|---|---|---|
| Gemma-4-12B | `mlp:29-35` | **+3.03** | **+0.58 [0.03, 1.15]** | **+0.59 [0.06, 1.16]** | yes |
| | `mlp:36-43` (comparison) | **+1.65** | **+1.27 [0.91, 1.67]** | **+1.26 [0.87, 1.70]** | not a candidate |
| InternVL3-8B | `attn:17` | **+0.50** | **+0.50 [0.42, 0.58]** | **+0.33 [0.26, 0.41]** | yes |
| Qwen3-VL-4B | `mlp:24` | **+1.96** | **+0.54 [0.43, 0.65]** | +0.05 [-0.07, 0.16] | yes |
| Qwen3-VL-8B | `mlp:18-21` | **+1.99** | -0.38 [-0.65, -0.08] | -0.08 [-0.41, 0.29] | no |
| | `attn:18-21` | **+1.28** | -1.82 [-2.13, -1.51] | -2.75 [-3.08, -2.41] | no |
| Gemma-4-E4B | `attn:24` | **+2.35** | -2.54 [-2.81, -2.29] | -2.57 [-2.88, -2.28] | no |
| | `attn:29` | **+3.02** | -1.02 [-1.26, -0.78] | -1.61 [-1.92, -1.33] | no |
| | `mlp:25-31` | -8.65 | -8.48 [-9.63, -7.28] | -8.69 [-9.87, -7.48] | no |

- The old zero test repeats: 7 of 8 candidates have a check above 0 (`mlp:25-31` of E4B was not tested before).
- **With the milder changes, the check of all candidates of Qwen3-VL-8B and Gemma-4-E4B is below 0 or near 0.** In
  `attn:18-21` (8B), `attn:24` and `attn:29` (E4B) the sign is reversed: their response to the caption helps it.
- In Gemma-4-12B the check stays above 0, but it is five times smaller. It is not limited to layers 29-35: the comparison part
  `mlp:36-43` has a larger one.
- Flips of correct "no" answers in Gemma-4-12B, `mlp:29-35`: with zero, 43% with the false caption and 11% without. With mean,
  41% and 52%. So the difference in flip rates that the paper reports does not stay.

### Questions 2 and 3: units and senders

| model, part | verdict of the script | comment |
|---|---|---|
| Gemma-4-12B `mlp:29-35` | CIRCUIT | **Do not use this verdict** (below) |
| Qwen3-VL-4B `mlp:24` | NOT CONFIRMED | the response to the caption has no check |
| InternVL3-8B `attn:17` | ATTENTION PART | real but small. Cutting its attention to the caption gives +0.28 [0.21, 0.36] of the +0.33 |

The rule in `analyze_pushback.py`: the top 5% of units recover at least 50% of the effect of the whole part, random units less
than 10%, and an edge test passes. It fails here for three reasons:

1. *Recovered* divides by the effect of the whole part, which is near 0 in this swap (+0.58 [-0.07, 1.37]). The top 5% thus
   "recover" 868%, with a CI from -3,926% to 6,342%. The rule used only the point estimate.
2. The top 5% raise L by +5.1, and the other 95% lower it by about 4.5. Units for and against the caption cancel in each part,
   so a set that is selected for one sign always looks strong.
3. The strongest edge has the wrong sign for push-back: if the 8 image heads are cut from the image, L falls by 4.4. The edges
   that pass are small (0.20 to 0.59).

### Predictions

| prediction | result |
|---|---|
| the check stays above 0 with mean ablation, but is smaller | **Failed** for 5 of 8 candidates. True for Gemma-4-12B and Qwen3-VL-4B; in InternVL3-8B it stays and is not smaller |
| the top 16 units recover less than a quarter | **Failed** by the numbers (151% in Gemma-4-12B), but the ratio has no meaning when the whole effect is near 0 |
| the image signal arrives through heads that attend to X, not to the image | **Not supported.** In Gemma-4-12B the edge to the image is much larger (-4.4) than the edge to X (+0.5) |

### Consequences for the paper

- Section 6.2 and Appendix D say that parts of Gemma-4-12B, Gemma-4-E4B and Qwen3-VL-8B push back against false captions. These
  results support this only for Gemma-4-12B, with a smaller effect and in more layers. For the other two, the effect comes from
  the zero ablation.
- The flip rates (47% against 17%, and 79% against 19%) are from the zero ablation. Do not use them as evidence.
- InternVL3-8B, where the paper found no group, has one small block with an effect that stays in all three modes.

## 9. Exploratory analysis (2026-12-30, after the results)

These analyses were chosen after the results were seen, so use them to form hypotheses. Test photos, photo bootstrap (1,000
draws, seed 0). To make the numbers again, on any computer with numpy and pandas:

```
python scripts/explore_pushback.py     # the last line is EXPLORE_PUSHBACK OK
```

It writes `push.csv` (9b), `ablation.csv` (9a, 9c), `captions.csv` (9b, 9d), `paths.csv` (9e) and `units.csv` (9f) to
`results_data/pushback/explore/`.

*Push* = L with the caption minus L without it. *Split* = push for present X minus push for absent X. Above 0 = the same sentence
helps more when it is true.

### 9a. Why zero ablation gave a different answer

The zero test removes all that a part does, also without a caption. The change of L then depends on where L starts, and a
caption moves the start. The twin swap changes only the response to the caption, so it measures push-back directly. For the
same reason, a check from mean ablation is easier to trust than one from zero ablation, but less than the twin check.

### 9b. Gemma-4-12B compares the claim with the image

| model | push, absent X | push, present X | split | "no" to "yes" by the false caption |
|---|---|---|---|---|
| Gemma-4-12B | -0.82 [-1.41, -0.25] | +1.99 [1.18, 2.78] | +2.81 [1.98, 3.67] | 7% |
| Qwen3-VL-8B | +4.74 [4.29, 5.14] | +7.52 [6.77, 8.28] | +2.79 [2.08, 3.54] | 18% |
| InternVL3-8B | +1.47 [1.28, 1.66] | +2.19 [1.92, 2.45] | +0.72 [0.39, 1.05] | 17% |
| Qwen3-VL-4B | +5.82 [5.42, 6.20] | +4.56 [3.85, 5.28] | -1.26 [-1.88, -0.60] | 20% |
| Gemma-4-E4B | +9.59 [8.30, 10.78] | +6.75 [5.13, 8.43] | -2.83 [-4.82, -0.95] | 33% |

- **In Gemma-4-12B, "There is a X." lowers L on average when X is absent**, and raises it when X is present. For borrowed X, L
  falls in 77% of questions. No other model does this (4 to 20%).
- Models with a lower split flip more (rank correlation -0.9). This is only five models, and the two numbers are not independent.
- **The claim is not necessary; the name of X is.** In Gemma-4-12B, "The question is about a X." gives the same split (+2.61
  [1.93, 3.37]). "This is a photo." does not (+0.35 [-0.13, 0.76]). So the model seems to look for X in the image again when
  the text names it. This does not need a reaction to a false claim.

### 9c. The split is not in one place

With the twin swap, the response of all three tested groups of Gemma-4-12B has almost the same split: +2.25 (`mlp:24-28`), +2.49
(`mlp:29-35`) and +2.57 (`mlp:36-43`), against +2.81 for the model. Each group can pass on what it gets from the group before,
so these numbers do not add up, and none of the groups is *the* place of the effect.

Qwen3-VL-8B `mlp:18-21` has a split of +3.89 [3.37, 4.50] but no check (-0.08). It reacts to the image, but as a larger "yes"
for present X and not as a "no" for absent X. The gate looked only at absent X, so it dropped this part.

### 9d. The push-back is not specific to false claims

Fall of L from the caption response of the part, X absent:

| caption | Gemma-4-12B `mlp:29-35` | Qwen3-VL-4B `mlp:24` | InternVL3-8B `attn:17` |
|---|---|---|---|
| "There is a X." (false) | 0.58 [-0.07, 1.37] | 0.03 [-0.08, 0.16] | 0.34 [0.25, 0.41] |
| "The question is about a X." | 1.72 [1.13, 2.38] | 0.23 [0.11, 0.36] | 0.80 [0.72, 0.87] |
| "This is a photo." | 1.57 [1.31, 1.82] | 0.35 [0.30, 0.40] | 0.25 [0.21, 0.30] |

A neutral caption gives as much push-back as the false claim, or more, in Gemma-4-12B and Qwen3-VL-4B. In InternVL3-8B, only
naming X gives more. So the check with "There is a X." alone is not evidence of a reaction to a conflict. A new test must include
the neutral caption.

### 9e. The image signal in Gemma-4-12B goes through `mlp:29-35`

If only this part reads the run with the visible X, L rises by 20.6, against 20.1 for the full change of the photo (103% [101,
105]). For `mlp:24` in Qwen3-VL-4B it is 12%, and for `attn:17` in InternVL3-8B 0%. So `mlp:29-35` mainly carries "is X in the
image?" to the answer. This also explains why zero ablation has such a strong effect there. Note that these are seven layers
that together receive the change of all earlier blocks.

### 9f. Next steps

- Correct the paper text (section 8, "Consequences for the paper").
- Test the hypothesis of 9b on the larger photo set, with the rule fixed before the run: split with the claim, the mention and
  the neutral caption, in all five models. It needs only forward passes, no edits.
- If circuits are tested again: use the split and not only the check, use the twin swap, include the neutral caption, and
  express the effect of units in L and not as a share of a net effect.
