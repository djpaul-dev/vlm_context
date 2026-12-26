# Push-back components

Status (2026-12-26): code written, no job run yet.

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
