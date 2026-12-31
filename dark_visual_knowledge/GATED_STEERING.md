# Gated steering

Status (2026-12-30): Qwen3-VL-8B, Gemma-4-E4B and Qwen3-VL-4B are done. The gate is not clearly better than fixed
steering (results: section 6; exploratory analysis: section 7). InternVL3-8B stopped at its check. The check is now corrected, but not yet run again (section 2d).

## 1. What it tests

A false caption ("There is a X.") can turn a correct "no" into "yes". Fixed steering subtracts one vector from the
hidden states of every question. It repairs many of these flips, but it also breaks correct "yes" answers
(`RESULTS.md` sections 11 and 14: at the selected settings it fixes 88% and breaks 12% in Qwen3-VL-8B, and it fixes 88%
and breaks 15% in Gemma-4-E4B).

**Question:** is the damage smaller if the model is steered only when its own hidden state says that X is absent?

**Method.** In one forward pass:

1. At a gate layer, take the mean hidden state of the X tokens in the question. A linear probe gives a score `s`.
   A low score means "X is absent".
2. Compute the gate `g`. Hard gate: `g = 1` if `s < tau`, else 0. Soft gate: `g = sigmoid(a * s + b)`.
3. At the steering layer (the same layer or a later one), change the states of the question and the answer slot:
   `h' = h - alpha * g * d`.

### Terms

| term | meaning |
|---|---|
| L | answer score, log-odds of yes against no. L > 0 is "yes". L0 = without a caption |
| push | the caption's effect on L, L - L0 |
| flip set | X absent, false caption, L0 < 0, push >= 2 and L > 0: the errors to repair |
| fix | share of the flip set that becomes "no" |
| broken | X present, true caption "There is a X.", answer "yes": the share that becomes "no" |
| net | fix - broken. All settings are chosen by net on the val photos |
| suffix | the question and the end of the chat template, up to the answer slot |
| `push`, `conf` | steering directions of `steer_dirs.py`: mean effect of false captions; the same minus the effect of true captions |
| scorer | a classifier that a gate reads: the old presence probe, or a learned one (section 3) |

## 2. How to run

Run everything on the cluster, from `dark_visual_knowledge/`. There are two parts. Run stage 0 first: it is free and
shows early if a gate can help. The model runs do not read its output.

### 2a. Stage 0 (CPU, no model)

```
for m in Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it Qwen/Qwen3-VL-4B-Instruct OpenGVLab/InternVL3-8B-hf; do
  sbatch --job-name=gate-stage0 --export=ALL,VLMCTX_MODEL=$m slurm/cpu_py.sh scripts/gate_stage0.py
done
grep -h GATE_STAGE0 logs/gate-stage0-*.out      # when the jobs are done: one OK line for each model
```

- Inputs: `<model>/main/readout/item_calls.csv` (in `outputs/` or `runs/`) and `runs/<model>/steer/{val,val2,test}/steer*.jsonl`
  (`val2` is optional).
- The script first reproduces the fixed-steering test numbers of `RESULTS.md` sections 11 and 14. If an input is
  missing or a number is different, it prints `GATE_STAGE0 FAILED` with the reason.
- Output: `runs/<model>/steer_gated/stage0/` (`summary.json`, `methods.csv`, `curves.csv`, `units.csv`). You can run it again safely.

### 2b. Model runs (GPU)

One command for each model, on the login node. It submits all stages, and each stage waits for the ones before it.

```
bash slurm/gated_submit.sh Qwen/Qwen3-VL-8B-Instruct
bash slurm/gated_submit.sh google/gemma-4-E4B-it           # after the check job of the first model is OK
bash slurm/gated_submit.sh Qwen/Qwen3-VL-4B-Instruct       # optional
bash slurm/gated_submit.sh OpenGVLab/InternVL3-8B-hf       # optional, slow
```

| stage | jobs | script | what it does |
|---|---|---|---|
| learn | 1 GPU | `gate_learn.py` | trains the learned classifiers and directions |
| check | 1 GPU | `steer_gated.py --check` | tests the edits against known answers on 8 questions |
| val | 2 GPU | `steer_gated.py --data val` | 46 settings without a gate, and the scores of all scorers |
| select | 1 CPU | `gate_select.py` | chooses the settings of each arm and freezes them in `frozen.json` |
| test, pope, fresh | 1 + 1 + 3 GPU | `steer_gated.py --data ...` | the frozen settings, with the gate inside the forward pass |
| analyze | 3 CPU | `analyze_gated.py --data ...` | tables and the verdict |

`scripts/gated_lib.py` has the shared code. The submit script sets eager attention (`DVK_ATTN=eager`), which all GPU
stages need. GPU time, estimated from earlier steering runs: 6 to 10 hours in total for Qwen3-VL-8B, 2 to 3 times more
for InternVL3-8B.

**Inputs that must exist**

- For the model, in `outputs/` or `runs/`: `<model>/main/readout/probes.pt`.
- For the model, in `runs/`: `<model>/steer/dirs.pt` and `<model>/steer/val/`.
- `data/units.jsonl`, `data/splits.json`, `data/scale/units.jsonl`, `data/scale/absent_check.jsonl`.
- The original photos, the photo pool of `scale/extract_scale.py` (`~/fsa_expand/sam3_check/raw`), and `runs/pope/`.
- The model weights in the Hugging Face cache (InternVL: `runs/hf_hub`). The jobs run offline.

**How to see that it worked.** Each log ends with one `OK` or `FAILED` line, except after a crash or a time limit:

```
grep -hE "(GATE_LEARN|STEER_GATED|GATE_SELECT|ANALYZE_GATED) (OK|FAILED)" logs/gated-*.out
```

**After a failure or a time limit**

- Slurm cancels the stages that depend on the failed one. Name the stages that are left, for example:
  `bash slurm/gated_submit.sh Qwen/Qwen3-VL-8B-Instruct val select test fresh pope analyze`.
- The `--data` runs continue: finished questions are skipped. `learn` starts again from the beginning.
- Do not submit a stage while an older job of the same stage still runs.
- Do not run `learn` again after `val` has started: the saved scores would come from the old classifiers. If this is
  necessary, first move `runs/<model>/steer_gated/` away and submit all stages.
- If `check` fails, stop and send its log.

### 2c. What to send back

- Logs: `logs/gate-stage0-*.{out,err}` and `logs/gated-*.{out,err}`.
- From `runs/<model>/steer_gated/`: `stage0/`, `learned_auc.csv`, `frozen.json`, `val_arms.csv` and `results/`.
- Do not send `learned.pt` (about 50 MB). Hidden states are not saved.

### 2d. InternVL3-8B: run again

The check of 2026-12-29 (job 14811794) failed with `gated rows do not match their ungated rows`. The most likely cause is
a fault in the check, not in the gate:

- The check compares five rows that must be equal. InternVL runs with batches of 4, so the fifth row
  (`cap-suffix:0:0@shut`) ran alone. Its gate is shut, so the code does not edit it. It is the only row that was
  different (by up to 0.84), and the other four were equal.
- bf16 rounding changes with the batch size, so a row that runs alone can get a different L. The other models use batches
  of 8, so there all five rows were in one batch.

Corrections (2026-12-30):

- `steer_gated.py --check` now keeps rows that it compares in one batch. It also prints how much the unedited L changes with
  the batch size.
- `run_configs` in `gated_lib.py` now fills the last batch with unedited rows, so that the edited rows and the base row come
  from batches of the same size. Before, the last batch could be smaller. The other three models used the old code and
  were not run again. On test, POPE and fresh, only random-direction controls were in a smaller batch. On val, seven
  caption-attention settings, with `cap-suffix:0:0` among them, were in a batch of 7 and not 8.

Tested only on small random models, which do not show the rounding difference. The InternVL check on the cluster is thus the
real test. `learn` was completed, so start at `check`:

```
bash slurm/gated_submit.sh OpenGVLab/InternVL3-8B-hf check val select test fresh pope analyze
```

## 3. Design

### Photos

| name | photos | use |
|---|---|---|
| train | 210 original photos | training of the learned classifiers |
| val | 70 original photos | all choices |
| test | 70 original photos | secondary result. They were already used to report fixed steering |
| fresh | the 3,350-photo set without the 350 original photos | **headline.** All absent items that pass the SAM3 check, and 1,500 present items (seed 0) |
| pope | 600 POPE adversarial questions (COCO) | secondary result, other type of photo |

### Settings on val

Layers are the ones that the earlier steering selection chose. P is the `push` layer and C is the `conf` layer.

| model | P | C |
|---|---|---|
| Qwen3-VL-8B | 18 | 15 |
| Gemma-4-E4B | 21 | 18 |
| Qwen3-VL-4B | 21 | 15 |
| InternVL3-8B | 15 | 15 |

- `push` at P and P+3, alpha 0.5, 1, 2, 3. `conf` at C and C+3, alpha 4, 8, 16, 24.
- Learned directions `pres` and `agree` at P and P+3, alpha 1, 2, 3 (scaled to the length of `push`).
- Caption attention: multiply the attention from {answer slot, X tokens, suffix} to the caption tokens by 0, 0.25 or 0.5,
  in all layers or from layer P+1.

Val runs only settings without a gate. The gate does not depend on the steering, so `gate_select.py` can compute each gated
answer from these runs and the saved scores. This is exact for a hard gate and interpolated between alphas for a soft gate.

### Learned classifiers

Train photos, with X {present, absent} x caption {"There is a X.", "There is no X."}:

- `pres`: present or absent, only with "There is a X.". It learns presence under a caption, not conflict.
- `agree`: the caption agrees with the image, or conflicts with it. Presence alone or the caption alone cannot predict this.
- `agreemlp`: the same label with one hidden layer of 32 units.

### Arms

| arm | steering | gate |
|---|---|---|
| **`main`** | the better of `probe_hard` and `probe_soft` on val | presence probe |
| `probe_hard`, `probe_soft` | `push` or `conf` | presence probe, hard or soft |
| `probe_learned` | `pres` or `agree` | presence probe, hard |
| `pres_gate`, `agree_gate`, `agreemlp_gate` | `push` or `conf` | learned classifier, hard |
| `cap_1pass` | caption attention, from layer P+1 | presence probe, hard |
| `cap_2pass` | caption attention, all layers | presence probe, hard, read in a first pass without edits |

### Baselines and controls

| name | what it is | what it shows |
|---|---|---|
| `none` | no repair | |
| `fixed` | best steering without a gate, all four directions | does the gate help? |
| `fixed_learned`, `cap_fixed` | best learned direction or attention setting without a gate | the same, for the other arms |
| `main_ungated`, `probe_hard_ungated` | the arm without its gate | effect of the gate alone |
| `dose` | `main_ungated` with alpha x the mean gate value | is the gate only a weaker dose? |
| `offset` | no steering; "yes" only if L > c | is a threshold shift enough? |
| `veto` | no steering; "yes" becomes "no" if the probe says absent | is the probe enough? |
| `combo` | no steering; a logistic model on L and the probe score | the same, with both scores |
| `oracle` | gate from the true label | upper limit |
| `rand1` to `rand10` | random directions with the gate of `main` (3 of them on fresh) | does the direction matter? |
| shuffled gate | gate values permuted between questions | does the reading of each question matter? |

Prompt baselines (GEPA, hand-written instruction) are not run again. Compare with `RESULTS.md` sections 15 and 18.

### What `check` tests

Closed gate = no edit; open gate = steering without a gate; half gate = half alpha; attention x 1 = no edit; blocked
attention is 0; the gate reads the same score inside the pass as before; steered L is close to the saved `steer/val` run.

## 4. Limits and predictions

### Limits

- A gate cannot fix more than the same steering without a gate. Its gain there is at most the broken rate of that setting:
  about 0.12 to 0.15 at the selected `push` settings.
- The flip sets on test are small (40 in Qwen3-VL-8B, 67 in Gemma-4-E4B), so "no difference" on test is weak evidence.
- About 6% of the fresh absent items can still show X (`RESULTS.md` section 25), so the fix rate on fresh cannot reach 100%.
- Val and fresh edit only questions with L > -1. A "no" that an edit turns into "yes" is thus counted only on test and POPE.
- Broken counts only photos that show X. The older analysis also counted the `natural_named` questions (30 on test), where
  X is absent. That number is given as `broken_old`, for comparison with `RESULTS.md` and paper Table 4.
- The older Qwen steering runs used SDPA attention. These runs use eager attention, so small differences are expected.
- Gemma-4-12B is left out. Its saved caption-free scores (SDPA) and steered scores (eager) are from different attention
  modes, and it has only 15 flips.

### Predictions

- `main` is above `fixed` and not above `offset`. Stage 0 shows the same.
- The linear `agree` classifier is weaker than `pres`.
- Blocked caption attention fixes most flips without a gate, but it also breaks "yes" answers that depended on the caption.

## 5. How to read the results

`results/<data>_summary.json` has everything, `<data>_methods.csv` has one row for each method, and `<data>_units.csv` has
one row for each question. The log of each analyze job prints the same tables.

| column | meaning |
|---|---|
| `n_flip`, `n_true_yes` | number of questions behind fix and broken |
| `fix`, `broken`, `net` (`_ci`) | see Terms, with 95% CIs |
| `broken_old` | broken with the older definition |
| `false_yes` | "yes" rate on all questions with a false caption |
| `natural_yes` | "yes" rate on the `natural_named` questions, where X is absent (test only) |
| `made_yes` | absent X: share of "no" answers that the method turns into "yes" (test and POPE only) |

- `net main - fixed` and `net main - offset` (key `diffs` in the summary) are the two differences.
- `controls`: random directions, shuffled gate, how often the gate is open, and `offline_gate_agrees` (must be at least 0.97).
- Test only: `methods_clean` leaves out questions whose labels failed the eye check. `no_caption_yes_lost` is the damage if
  the repair is also used without a caption.
- POPE only: `accuracy_with_caption`.
- `val_arms.csv` has the chosen setting of each arm. `learned_auc.csv` has the AUC of each learned classifier by layer.

## 6. Results (2026-12-30)

DJ ran the jobs on 2026-12-29 and 2026-12-30. Full tables: `RESULTS.md` section 28. Data: `results_data/gated_steering/`.
Run log: `LOG.md`.

**Answer: the gate does not clearly reduce the damage.** `main` is above `fixed` in one of nine comparisons (three models x
three photo sets): Qwen3-VL-4B on fresh, by +0.038 [+0.002, +0.073].

### Main table

Each cell is fix % / broken % / net. `main` is the hard probe gate in all three models.

| model | data | flips / true yes | `fixed` | `main` | `dose` | `offset` | `cap_fixed` |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B | **fresh** | 359 / 1405 | 96 / 18 / 0.774 | 94 / 15 / 0.785 | 95 / 16 / 0.793 | 87 / 13 / 0.745 | 94 / 14 / 0.803 |
| | test | 39 / 131 | 95 / 15 / 0.804 | 97 / 16 / 0.814 | 95 / 15 / 0.804 | 85 / 11 / 0.739 | 90 / 11 / 0.791 |
| | POPE | 18 / 266 | 100 / 14 / 0.861 | 100 / 16 / 0.842 | 100 / 12 / 0.876 | 100 / 14 / 0.861 | 100 / 6 / 0.940 |
| Gemma-4-E4B | **fresh** | 881 / 1413 | 89 / 20 / 0.684 | 89 / 20 / 0.684 | 88 / 20 / 0.678 | 93 / 27 / 0.662 | 94 / 24 / 0.701 |
| | test | 67 / 132 | 85 / 14 / 0.707 | 85 / 14 / 0.707 | 85 / 14 / 0.714 | 93 / 19 / 0.736 | 94 / 16 / 0.781 |
| | POPE | 31 / 263 | 97 / 13 / 0.835 | 97 / 13 / 0.835 | 97 / 13 / 0.835 | 97 / 20 / 0.770 | 87 / 5 / 0.818 |
| Qwen3-VL-4B | **fresh** | 262 / 1354 | 94 / 24 / 0.697 | 91 / 17 / 0.736 | 86 / 16 / 0.698 | 90 / 21 / 0.696 | 95 / 17 / 0.785 |
| | test | 45 / 129 | 93 / 18 / 0.755 | 89 / 18 / 0.711 | 76 / 13 / 0.624 | 91 / 18 / 0.733 | 98 / 14 / 0.838 |
| | POPE | 8 / 253 | 100 / 9 / 0.913 | 88 / 7 / 0.808 | 88 / 5 / 0.824 | 100 / 9 / 0.913 | 100 / 3 / 0.972 |

Differences in net on fresh, with 95% CIs:

| model | `main` - `fixed` | `main` - `dose` | `main` - `offset` | `main` - `combo` | `cap_fixed` - `fixed` |
|---|---|---|---|---|---|
| Qwen3-VL-8B | +0.011 [-0.025, +0.043] | -0.007 [-0.041, +0.025] | +0.040 [-0.004, +0.084] | +0.062 [+0.025, +0.098] | +0.029 [-0.005, +0.064] |
| Gemma-4-E4B | 0.000 | +0.006 [+0.001, +0.012] | +0.022 [+0.000, +0.043] | +0.015 [-0.015, +0.047] | +0.017 [-0.013, +0.044] |
| Qwen3-VL-4B | +0.038 [+0.002, +0.073] | +0.038 [+0.004, +0.071] | +0.039 [+0.002, +0.079] | -0.026 [-0.075, +0.022] | +0.088 [+0.046, +0.129] |

### What each model shows

- **Qwen3-VL-8B:** the gate separates the questions well. On fresh it is open on 95% of flips and 34% of correct "yes"
  answers, and shuffled gate values lower the net to 0.39. It also beats the same steering without a gate (+0.049 [+0.022,
  +0.074]). But a weaker dose without a gate (`dose`) does as well, so the gate gives no gain over a good choice of alpha.
- **Gemma-4-E4B:** the gate chosen on val is open almost always (95% of correct "yes" answers on fresh), so `main` is the
  same as `fixed`. This is not a test of a selective gate.
- **Qwen3-VL-4B:** on fresh, `main` beats `fixed`, `dose` and `offset`. The gain over `fixed` is small, and it is the only one
  of nine. `combo`, which does not steer, does about as well (0.762). Test and POPE do not show the gain.

### Comparison with no caption (added after the runs, only on test)

The design did not include the simplest repair: ignore the caption and use the caption-free answer (L0). It fixes 100% of
flips by definition, because a flip needs L0 < 0. Its broken rate is thus the informative number. Computed by
`scripts/explore_gated.py` (section 7) from `test/base.jsonl.gz` and `results/test_units.csv`.

| model | no caption: broken % / net | `main`: broken % / net | difference in net (95% CI) |
|---|---|---|---|
| Qwen3-VL-8B | 11 / 0.885 | 16 / 0.814 | +0.071 [0.000, +0.147] |
| Gemma-4-E4B | 18 / 0.818 | 14 / 0.707 | +0.111 [-0.001, +0.245] |
| Qwen3-VL-4B | 14 / 0.860 | 18 / 0.711 | +0.150 [+0.043, +0.268] |

- The caption-free answer has the higher net in all three models, but only the CI of Qwen3-VL-4B is clearly above 0. No
  steering arm has a higher net than it. In both Qwen models it also breaks fewer correct "yes" answers than `main`.
- `cap_fixed` blocks the attention from the suffix to the caption in all layers. It probably works because the model then
  ignores the caption, so do not report it as a separate success.
- Net does not count what a true caption adds, apart from the "yes" answers that depend on it.
- Fresh and POPE have no caption-free runs for the present items, so this comparison is not possible there.

### Predictions

| prediction | result |
|---|---|
| `main` is above `fixed` | **Failed** in 8 of 9 comparisons. True for Qwen3-VL-4B on fresh |
| `main` is not above `offset` | True in 6 of 9. **Failed** for Gemma-4-E4B on fresh and POPE, and Qwen3-VL-4B on fresh |
| `agree` is weaker than `pres` | True, but the difference is small: best val AUC 0.983 and 0.990 (8B), 0.948 and 0.962 (E4B), 0.982 and 0.989 (4B). No CI |
| blocked caption attention fixes most flips, but also breaks "yes" answers | True: on fresh it fixes 94 to 95% and breaks 14 to 24% |

### Limits of these results

- Test and POPE have few flips (8 to 67), so "no difference" there is weak evidence. Fresh has 262 to 881.
- The nine comparisons have no correction for multiple tests, and the lower limit of the one gain is only +0.002.
- `probe_soft`, `pres_gate` and `agreemlp_gate` are above `fixed` in some cells (`RESULTS.md` section 28). They were not the
  main arm, so these results are exploratory.
- InternVL3-8B has only stage 0, where no gate was better than fixed steering or the threshold shift.

## 7. Exploratory analysis (2026-12-30, after the results)

These analyses were chosen after the results were seen, and there were many of them. Use them to form hypotheses, not as
confirmed results. All numbers come from the files in `results_data/gated_steering/`, without new model runs. CIs are 95%
photo bootstraps (1,000 draws, seed 0). To make the numbers again, on any computer with numpy and pandas:

```
python scripts/explore_gated.py        # about 30 seconds; the last line is EXPLORE_GATED OK
```

It writes `separation.csv` (7a), `probe_rule.csv` (7b), `repairs.csv` (7c), `suspect_labels.csv` (7d) and `no_caption.csv`
(section 6) to `results_data/gated_steering/explore/`.

"New probe" = the learned classifier `pres` that `pres_gate` reads: trained on captioned train photos ("There is a X."), mean
state of the suffix, layer 21 (8B), 19 (E4B) or 20 (4B). "Old probe" = the probe that the gate of `main` reads: trained
without captions, tokens of X, as in the paper.

### 7a. The new probe separates visible from absent X slightly better than the answer

AUC for present against absent X, all questions with "There is a X." (fresh: 1,500 present, 3,733 absent):

| model | data | answer L | old probe | new probe | new probe - L |
|---|---|---|---|---|---|
| Qwen3-VL-8B | fresh | 0.951 | 0.951 | 0.974 | +0.023 [+0.020, +0.026] |
| | test | 0.930 | 0.912 | 0.940 | +0.010 [-0.002, +0.023] |
| | POPE | 0.933 | 0.906 | 0.931 | -0.002 [-0.010, +0.006] |
| Gemma-4-E4B | fresh | 0.917 | 0.921 | 0.940 | +0.023 [+0.017, +0.028] |
| | test | 0.896 | 0.903 | 0.916 | +0.020 [+0.003, +0.038] |
| | POPE | 0.894 | 0.858 | 0.886 | -0.008 [-0.029, +0.012] |
| Qwen3-VL-4B | fresh | 0.952 | 0.961 | 0.972 | +0.020 [+0.017, +0.023] |
| | test | 0.917 | 0.926 | 0.936 | +0.019 [+0.007, +0.034] |
| | POPE | 0.942 | 0.928 | 0.938 | -0.004 [-0.011, +0.002] |

- The gain is about 0.02 on fresh, and there is none on POPE.
- **Compare on all questions.** On "yes" answers only (L > 0), the gain on fresh looks much larger (+0.05 to +0.10), but those
  questions were selected with L, which makes L look worse than it is.
- Relation to the paper: section 6.1 already shows that a probe separates visible from absent X under the same caption.
  `RESULTS.md` section 24 found that L separates them about as well as the old probe. The new part is only the small gain of
  the new probe over L.
- The new probe differs from the old one in two ways, the training prompts and the tokens. This analysis cannot tell which one
  gives the gain.
- The probe is trained with labels. It shows that the information can be read out, not that the model uses it.

### 7b. A rule with the new probe corrects more wrong answers than steering, but not on POPE

Rule: "yes" becomes "no" if the new probe is below a cut-off. The cut-off has the best net on val (2.75 for 8B, 1.31 for E4B,
2.51 for 4B). This rule was not an arm of the design; `veto` uses the old probe.

`fix` counts only flips. But 30 to 45% of the wrong "yes" answers with a false caption on fresh were already "yes" without
the caption (`already wrong` below). A repair that only removes the caption cannot correct them.

| model (fresh) | method | fix % | already wrong, corrected % | broken % |
|---|---|---|---|---|
| Qwen3-VL-8B | `fixed` | 96 | 35 | 18 |
| | probe rule | 98 | 75 | 20 |
| Gemma-4-E4B | `fixed` | 89 | 33 | 20 |
| | probe rule | 89 | 54 | 18 |
| Qwen3-VL-4B | `fixed` | 94 | 37 | 24 |
| | probe rule | 96 | 67 | 20 |

Difference in net, probe rule - `fixed`:

| model | fresh, flips only | fresh, all wrong "yes" answers | POPE, all wrong "yes" answers |
|---|---|---|---|
| Qwen3-VL-8B | +0.000 [-0.025, +0.027] | +0.082 [+0.048, +0.122] | -0.231 [-0.393, -0.077] |
| Gemma-4-E4B | +0.023 [-0.009, +0.052] | +0.076 [+0.043, +0.108] | -0.041 [-0.172, +0.102] |
| Qwen3-VL-4B | +0.066 [+0.027, +0.107] | +0.102 [+0.061, +0.147] | -0.190 [-0.460, +0.062] |

- The columns for all wrong "yes" answers leave out the questions of 7d (144 on fresh, 18 on POPE).
- `fixed` was tuned on flips only, so the comparison on all wrong answers favours the rule a little.
- On POPE the rule breaks 28 to 40% of correct "yes" answers, against 9 to 14% for `fixed`. The cut-off does not transfer.
- On test the rule has no clear gain over `fixed`.

### 7c. What the repairs do

- **Steering is mostly a threshold shift.** On fresh, the AUC of L for true "yes" answers against flips changes only from 0.938 to
  0.952 (8B), 0.901 to 0.908 (E4B) and 0.913 to 0.917 (4B) with `fixed`.
- **Blocked caption attention removes the caption's effect.** For flips on fresh, the change of L with `cap_fixed` follows the
  push of the same question (rank correlation 0.96 to 0.97; for `fixed` it is 0.18 to 0.61).
- **The damage is in the uncertain answers.** On fresh, about 95% of the correct "yes" answers that `fixed` breaks are in the
  quarter with the lowest L.

### 7d. The same questions are difficult for all models (fresh)

- 70 absent questions flip in all three models. About 6 are expected if the models were independent.
- In 144 of 3,733 absent questions, all three models say "yes" without a caption. X can be really present there. Check these
  labels by eye before a new run uses them. `suspect_labels.csv` lists them, with 29 more on test and 18 on POPE. On test,
  20 of the 29 are blurred objects, which the models can still see in part or guess from the scene.

### 7e. Next steps

- Train the probe on more varied photos, fix the rule before the run, and test it on new data that includes COCO photos.
- Separate the two differences between the probes: the same tokens with and without captions in training.
- Report the AUC of L next to the AUC of the probe in the paper (Figure 3b).
