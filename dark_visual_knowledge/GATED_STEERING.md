# Gated steering

Status (2026-12-26): code written, no job run yet.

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
