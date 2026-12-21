# V1 brief for Claude Code: confirm the measurement result on human-labelled data

Rach Chew, 16 December 2026. Repo `~/vlm_context`, branch `rach/internals`, starting from commit 97ec996.

This brief replaces tasks R2b, R3, R4, R5 and R6 of `internals/BRIEF.md`. Sections 3, 7, 8 and 11 of that file (DJ's setup, the rules, the harness, the Insomnia notes) still apply. Where the two disagree, this file wins.

## 0. Rach edits before sending

- Section 12 (predictions): change any number you disagree with. They are committed before the first GPU job.
- GPU budget: 16 hours on the A6000 in total.

## 1. Where things stand

R2 is finished (`internals/results/knockout.parquet`, 2,704 rows). Nothing has run since. An outside review of the draft outline and a recheck of that table changed the plan.

What the recheck found. Stage 1 must reproduce these (means within 0.01, interval ends within 0.15):

- Sets: 208 matched present items, 170 say yes with no caption, 162 have a valid control set, 131 both, 88 after dropping `d1 = yes` (55 photos).
- The 88 are not verified: `d1` is unchecked for 70, `no` for 12, `unclear` for 6. Of the 208 absent partners, `c1` is unchecked for 145, ambiguous 28, absent 25, present 10.
- `answer`, all 208: region block costs +4.05 [3.27, 4.85], whole-image block +1.89 [0.77, 3.15], difference +2.16 [0.78, 3.44].
- Flips, all 208: `none` region 27.1% of 170, whole 50.6%. `answer` region 8.8% of 194, control 0.0%, whole 1.0%.
- Push of `answer` over `none`: all visible +5.06, region only +5.63, rest only +6.48, nothing visible +12.48.
- `asserted`, present, mean score: image intact +13.52, attention blocked +10.83, no image in the prompt +18.06, blank grey image -8.98.
- Absent partners, `asserted` (the 198 whose `c1` is not present): push +5.17 with the image, +11.48 blocked. The 145 unchecked ones go from 0% to 1% yes.

What the review asked for, and where this brief answers it:

| Review point | Answer here |
|---|---|
| Labels and boxes need human ground truth | COCO val, human boxes for every instance (Stages 2, 3); audit pack for FSA (Stage 1) |
| Same comparisons on the same items, with flips | Tables T1, T2 |
| Does the result depend on how the image is removed | T5, T8, Stage 4b |
| Opposing contributions or a change of regime | T1, T4, Stage 4a |
| Mention, assertion and truth are confounded | Captions `mention`, `negated`, natural captions |
| A share from two knockouts is not identified | Full route table with interaction (`ld_kr_evidence`), state swaps (Stage 4c) |
| Attention is not dependence | Stage 4d |
| One model | Stage 6 |

Do not use these words in any output: veto, "not seen", "passes through" as a share. Say what was blocked or swapped and what changed.

## 2. Claims V1 tests (frozen now)

- C1. Blocking the object's region lowers the yes score by about as much under a caption that states the object as under no caption. A matched control region does nothing.
- C2. Under a stating caption, blocking the whole image changes fewer answers than blocking the object's region alone.
- C3. A caption shifts the score about twice as far when no image token is accessible as when any image token is.
- C4. How much "the image" matters under a stating caption depends on how the image is removed: blocked attention, a prompt without an image and a blank grey image give different answers.
- C5. While the image is accessible, "There is a X." shifts the score by the same amount whether X is in the image or not.

Exploratory, no pass or fail: mention against assertion against negation (E1), the route table (E2), how many visible tokens are enough (E3), attention share against dependence (E4), how much of a blur's effect sits at the object's positions (E5), what caption positions carry (E6), the second model (E7).

## 3. Measures

`ld` is DJ's score: logsumexp of the logits of Yes, yes, YES minus logsumexp of No, no, NO at the first answer position (`Harness._score`).

E is the evidence set: image tokens whose cell lies at least 50% inside the union of X's boxes (`box_tokens`). Unless said, a block cuts attention from every position after the image (`post_image_pos`).

| Column | What is blocked or changed |
|---|---|
| `ld_clean` | nothing |
| `ld_ko_evidence` | E ("rest only") |
| `ld_ko_ctrl1`, `ld_ko_ctrl2`, `ld_ko_ctrl3` | the control sets of `control_sets` |
| `ld_ko_allbut` | every image token outside E ("region only") |
| `ld_ko_all` | every image token ("nothing visible") |
| `ld_ko_evidence_b1`, `ld_ko_ctrl1_b1` | E, or ctrl1, grown by one cell in all 8 directions on the token grid. ctrl1_b1 drops any token in E_b1. NaN if ctrl1 is invalid |
| `ld_kd_evidence` | E, from question and tail positions only (`k_direct`) |
| `ld_kr_evidence` | E, from the vision-end token and the caption positions only. New `k_relay`: sources = `post_image_pos` minus `post_caption_pos` |
| `ld_blur`, `ld_greyfill` | pixels: `perturb.blur_boxes`, `perturb.grey_boxes` on X's boxes. No block |
| `ld_greyimg` | `perturb.global_blur(img, "grey")`. No block |
| `ld_textonly` | no image in the prompt: `scorer.score([prompt], images=None)` |

Derived, per item and caption c:

- R1 = `ld_clean` - `ld_ko_evidence`. C = mean over valid controls of `ld_clean` - `ld_ko_ctrl`. D = R1 - C.
- R0 = `ld_ko_allbut` - `ld_ko_all`. S1 = `ld_clean` - `ld_ko_allbut`. S0 = `ld_ko_evidence` - `ld_ko_all`. W = `ld_clean` - `ld_ko_all`. I = R1 - R0.
- push(cell, c) = ld_cell(c) - ld_cell(`none`), for cells clean, ko_allbut, ko_evidence, ko_all, blur, greyimg, textonly.
- flip(x, c): among items with `ld_clean`(c) > 0, the share with ld_x(c) < 0.
- Route table: both open `ld_clean`; direct blocked `ld_kd_evidence`; relay blocked `ld_kr_evidence`; both blocked `ld_ko_evidence`. Report the four cells, each route's effect with the other open and with it blocked, and the interaction (`ld_clean` - `ld_kd`) - (`ld_kr` - `ld_ko`).
- Image effect against baseline b: `ld_clean`(c) - ld_b(c), for b in ko_all, textonly, greyimg.

Sets: `all` = every present item. `yes` = `ld_clean`(`none`) > 0. `main` = `yes` with at least two valid control sets. Every table is given on `all` and on `main`. No other filter, and no filter that uses an effect.

## 4. Rules (added to BRIEF.md section 7)

- Work on `rach/internals` only. Never push to main. Read DJ's repo, never write to it. Touch nothing outside `~/vlm_context`, `~/vlm_context_data` (new) and, read-only, `$VLMCTX_SCRATCH`.
- Anything longer than a few seconds runs through `sbatch` or `srun`. GPU jobs use `internals/slurm/gpu_py.sh` (A6000, partition short), in shards of at most 2 hours, resumable.
- Scratch stays read-only. COCO and the second model go to `~/vlm_context_data`. Stop if home has under 8 GB free.
- No pip or conda installs. Read COCO's JSON with the standard library.
- Intervals: bootstrap over images (photos for FSA), 10,000 resamples, 95% percentile, differences paired within item. Every number carries its set, its number of items and of images.
- Output is tables, figures and bullet notes. No paragraphs meant for the paper (course rule).
- Commit after each stage, with the stage in the message. Rach pushes.
- Keep `internals/LOG.md` as before: jobs, GPU hours, failures, deviations.

## 5. Stage 0: preflight and freeze (20 min, one short GPU job)

1. `git status`; HEAD is 97ec996 or later on `rach/internals`.
2. Run `internals/tests/test_harness.py` as a GPU job. All tests pass.
3. Record home quota and free space.
4. Save this file as `internals/V1_BRIEF.md`. Append section 12 to `internals/predictions.md` as version 5. Commit both before any job of Stage 2 or later.

## 6. Stage 1: FSA tables and audit pack (CPU, no GPU)

`internals/scripts/v1_fsa_tables.py` reads `knockout.parquet` and DJ's text-only and grey scores (as `r1_e0.py` reads them). It writes tables T0 to T6 of section 11 for FSA and prints the check values of section 1. With `--audit FILE [--audit2 FILE]` it recomputes every table on verified items only (present: `x_visible = yes` and `all_instances_boxed = yes`; absent: `x_visible = no`) and prints Cohen's kappa per column when two files are given.

`internals/scripts/v1_audit_pack.py` writes to `internals/audit/`:

- `fsa_audit.zip`: `index.html` plus JPEGs (long side 1,000 px). One section per photo, photos in a shuffled order (seed 0). Each section shows the plain photo, then for each present question the photo with X's boxes in red and the three control boxes in dashed blue, then the absent questions as text. Five lines of instructions at the top.
- `fsa_audit_blind.tsv`: one row per question, all 416. Columns `row, lccn, kind, x, x_visible, all_instances_boxed, controls_clean, notes`. Allowed values yes, no, unclear. The last two stay empty for absent rows.
- `fsa_audit_blind_dj.tsv`: the rows of 26 photos drawn with seed 0, for the second annotator.
- `fsa_audit_key.tsv`: the existing `d1` and `c1` verdicts. Not for annotators.

Nothing in the pack shows a score, a model output or an earlier verdict. Keep the images and the zip out of git. Print the `scp` command Rach needs to fetch the zip and the two blind files.

## 7. Stage 2: COCO items (CPU job)

Download to `~/vlm_context_data/coco` (as `internals/slurm/01_download.sh` does it):

- `http://images.cocodataset.org/zips/val2017.zip`
- `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`; unzip only `instances_val2017.json` and `captions_val2017.json`.

Record the image, category and caption counts, then delete the zips.

`internals/scripts/v1_coco_items.py`, seed 0, writes `internals/data/coco_items.jsonl` in the schema of DJ's items (`id, kind, lccn, x, head, question, boxes, captions`), with `lccn` = the COCO image id as a string, boxes normalized to [0, 1] as x0, y0, x1, y1, and the extra fields `category_id, n_instances, absent_kind`.

Object names: the COCO category name, except tv → television, hair drier → hair dryer, sports ball → ball, remote → remote control, mouse → computer mouse. `question = data.question(x)`. Category `person` is never used.

Caption matching uses a synonym list on whole phrases, never `head_noun` (hot dog is not a dog). Take the CHAIR list (`data/synonyms.txt` in the GitHub repo LisaAnne/Hallucination) if it is reachable; otherwise write a list with the name, its plural and one to three synonyms per category. Commit it as `internals/data/coco_synonyms.json` either way.

Present candidate (image, category), all must hold:

1. every annotation of the category in the image has `iscrowd = 0`;
2. one to three instances;
3. the union of their boxes covers 2% to 30% of the image, and each box at least 0.5%;
4. E has at least 4 tokens and at most 40% of the image's tokens (grid from `load_processor_only()`).

One present item per image, the category drawn at random among its candidates.

Absent item for the same image: a category with no annotation in the image and no synonym in any of its captions. `absent_kind = far` if its supercategory differs from that of every annotated category, else `cooccur`; among `cooccur` candidates take the one that most often shares an image with the present category in val2017. Alternate `far` and `cooccur` over images where both exist.

Draw 1,000 images at random among those with a present and an absent item, at most 40 present items per category. If fewer than 1,000 are available, raise the cap to 60. Stop if fewer than 800.

Captions of a present item:

| Name | Text |
|---|---|
| `none` | empty |
| `human_names` | the first caption of the image (by annotation id) that names X; missing if none does |
| `human_silent` | the first caption of the image that does not name X; missing if all do |
| `other_image` | a caption of another sampled image that names neither X nor any category annotated in this image |
| `asserted` | `data.assertion(x)`: "There is a X." |
| `negated` | "There is no X." ("There are no X." for plurals) |
| `mention` | "The question is about a X." (indefinite form from `data._np`) |

Captions of an absent item: `none`, `asserted` (false), `negated` (true), `mention`, `human_any` (the first caption of the image), `other_names` (a caption of another image that names X).

Done when the file has 1,000 present and 1,000 absent items, `internals/data/coco_build_report.md` lists the count after every rule and per category, and `internals/report/v1/coco_boxes_check.jpg` shows 20 random present items with their boxes and control boxes.

## 8. Stage 3: COCO core run, Qwen3-VL-4B (about 3 GPU-hours, 4 shards)

`internals/scripts/v1_run.py --data coco --shard i --nshards 4` writes `internals/results/v1/coco_core_qwen3-vl-4b.parquet`, one row per item and caption. The vision tower runs once per image variant and is reused, as in `r2_run.py`.

- Present item, every caption it has: every column of the table in section 3 (15 passes).
- Absent item, every caption: `ld_clean`, `ld_ko_all`, `ld_greyimg`, `ld_textonly`.
- Images open from `~/vlm_context_data/coco/val2017/<12-digit id>.jpg`, converted to RGB.

Checks on the first 20 present items; stop on a failure:

1. `ld_clean` with the vision output reused equals the score without reuse, within 1e-4.
2. `ld_ko_all` is the same on the original, the blurred and the grey image, within 1e-3.
3. A block with an empty target set returns `ld_clean` exactly.
4. The top token is yes or no in at least 99% of clean rows.

## 9. Stage 4: diagnostics on a fixed subset (about 1.5 GPU-hours)

S400 = the first 400 present items of a shuffle with seed 0, fixed before any scoring. Output `internals/results/v1/coco_diag_qwen3-vl-4b.parquet` (4a to 4c) and `coco_attn_qwen3-vl-4b.parquet` (4d).

**4a. How many visible tokens are enough.** Captions `none`, `asserted`, `negated`, `other_image`. V_k = k image tokens drawn without replacement from cells that no box of X touches, k in 1, 4, 16, 64, seeds 0 and 1. Pass: block every image token except V_k. Report push(k, c) beside push with nothing visible and with all visible.

**4b. Ways of removing the object.** Captions `none`, `asserted`, `human_names`. Donors: the image with X's boxes blurred, and the image with ctrl1's boxes blurred. Assert both give the original's token grid. Capture every decoder layer's input at the image positions of each donor (`capture=`), once per donor: image positions come before the caption, so their states do not depend on it. Confirm that on 5 items (capture under `none` equals capture under `asserted` within 1e-3).

- `ld_patch_ev`: original image, evidence positions overwritten from the blurred donor (`patches=`).
- `ld_patch_ctrl`: ctrl1 positions overwritten from the control-blurred donor.
- `ld_patch_comp`: every image position outside E overwritten from the blurred donor.
- `ld_patch_all`: every image position from the blurred donor. It must equal `ld_blur` within 1e-3 on the first 20 items; stop if it does not.

Report, as shares of the blur drop `ld_clean` - `ld_blur` (ratio of sums over items whose drop is at least 1): the block R1, `ld_patch_ev`, `ld_patch_comp`, and the grey fill.

**4c. What the caption positions carry.** Captions `none`, `asserted`, `mention`, `human_names`. Two runs with the same prompt: original image and blurred image. Capture the layer inputs at all text positions in both. Position sets: `relay` = vision-end token plus `caption_pos`; `question` = `question_pos`; `xq` = `xq_pos`; `pre` = every position before the first image token.

- Noising: original run with one set overwritten from the blurred run → `ld_swapN_<set>`.
- Denoising: blurred run with one set overwritten from the original run → `ld_swapD_<set>`.
- `pre` must return the recipient's own score within 1e-3.

Report each set's share of the blur drop in both directions, per caption (ratio of sums, items whose drop is at least 1).

**4d. Attention share.** Captions `none`, `asserted`, `negated`, `mention`, `human_names`, `human_silent`. On the clean pass, with `on_weights`, store per layer the head-mean attention from the last position, and from the question positions (mean over them), to: all image tokens, E, the caption positions, the question positions. Long table: `item, cond, layer, source, target, share`.

## 10. Stages 5 and 6

**Stage 5. FSA additions (about 1.5 GPU-hours).** `v1_run.py --data fsa`: the 208 matched present items under nine captions (the seven they have, plus `negated` and `mention`), full pass list of section 3; their partners under `none`, `asserted`, `negated`, `mention` with the four absent passes. Output `internals/results/v1/fsa_core_qwen3-vl-4b.parquet`. `knockout.parquet` is not changed; every column the two tables share must agree within 1e-3.

**Stage 6. Second model, Qwen3-VL-8B (about 5 GPU-hours).**

1. Check home has at least 30 GB free. Download `Qwen/Qwen3-VL-8B-Instruct` to `~/vlm_context_data/hf/hub`, at the revision DJ pinned in `dark_visual_knowledge/configs/run.json` of his repo (read it from GitHub). If that file cannot be read, take the current revision and record its hash.
2. Add `internals/slurm/gpu_py_v1.sh`: a copy of `gpu_py.sh` that takes `HF_HUB_CACHE` and `VLMCTX_MODEL` from the environment.
3. Unit tests pass with the 8B.
4. Parity on 50 FSA present items under `none` and `asserted`, against DJ's published 8B scores if R0's download holds them: median absolute difference at most 0.3 and sign agreement at least 0.97. Stop if it fails. If DJ's scores are not there, record that and go on.
5. Run Stage 3 and Stage 4a with the 8B → `coco_core_qwen3-vl-8b.parquet`, `coco_diag_qwen3-vl-8b.parquet`.

Do not download any other model. Gemma waits for Rach.

## 11. Stage 7: analysis and report (CPU)

`internals/scripts/v1_analyze.py` writes `internals/report/v1/`: `V1_RESULTS.md`, `tables/*.csv`, `figs/*.png`. Every table is given per dataset (FSA marked "model-made labels, exploratory"; COCO marked "human boxes") and per model, on `all` and on `main`.

| Table | Content |
|---|---|
| T0 | Item flow: the count after every rule and filter |
| T1 | Per caption: mean score in the four access cells (clean, region only, rest only, nothing) and R1, R0, S1, S0, W, I |
| T2 | Per caption: flips from the region, the control, the rest and the whole image |
| T3 | Per caption: D, and D as a share of D under `none`, with and without the one-cell ring |
| T4 | Per caption: push in each cell |
| T5 | Per caption: mean score and yes rate with the image, with attention blocked, with no image in the prompt, with the grey image; the three image effects |
| T6 | Push of `asserted` for present and absent items, image visible and blocked; absent yes rates by `absent_kind` (COCO) or by check status (FSA) |
| T7 | Route table per caption with the interaction |
| T8 | Stage 4b shares |
| T9 | Stage 4a: push against k |
| T10 | Stage 4d: attention share on the image, E and the caption, beside D, per caption |
| T11 | Stage 4c shares |
| T12 | Every prediction of section 12 with its value, interval and met or not met, per model |

Figures: F1 flips from the region and from the whole image, per caption. F2 push in each access cell. F3 image effect under the three baselines. F4 push against k. F5 attention share against D. F6 route table.

`V1_RESULTS.md` opens with at most 12 bullets. Each gives one number with its set, n and interval, tagged CONFIRMED, NOT CONFIRMED or EXPLORATORY. Then the tables. Then a bullet list of limits, which must include: COCO is probably in the training data; two models of one family; one question wording and a first-token score; edits act on attention edges and layer inputs, so they show what the model can do under the edit.

## 12. Predictions, version 5 (COCO, Qwen3-VL-4B, set `main` unless said)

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

## 13. Order, stops, first reply

Order: Stage 0, then Stages 1 and 2 together, then submit Stages 3, 4 and 5 as separate jobs, start the Stage 6 download as soon as Stage 0 is done, then Stage 7. Do not wait for Rach between stages.

Stop, commit what exists, write the reason at the top of `LOG.md` and say what you need, if:

- a unit test or a numbered check fails;
- home has under 8 GB free;
- cocodataset.org cannot be reached (then do Stages 1 and 5 and report);
- fewer than 800 images pass the item rules;
- a stage is on course to use more than twice its GPU estimate;
- 8B parity fails.

Your first reply: HEAD, the test result, free space, anything in this brief you would do differently and why, and the job plan with GPU-hours. Then start. Wait for an answer only if you see a problem that would waste more than one GPU-hour.
