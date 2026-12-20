# Numbers log: internals track

Numbers and file names only, newest entry last. Dates are 2026.

## 13 Dec. R0: setup and environment parity

### Jobs

| Job | What | State | Time | Node |
|---|---|---|---|---|
| 14397302 | `internals/slurm/00_setup_env.sh` | completed | 20:45 | ins072 |
| 14397326 | `internals/slurm/01_download.sh` | download completed; my checks script crashed on a missing field | 02:01 | ins075 |
| 14397538 | `internals/scripts/r0_checks.py` | completed, all checks pass | 00:34 | ins053 |
| 14397540 | `internals/scripts/r0_parity_env.py --batched` | failed its Done-when (largest difference) | 02:48 | ins094, RTX A6000 |
| 14397541 | `internals/scripts/tf_source_diff.sh` | completed | 00:29 | ins075 |

### Environment (`internals/env_freeze.txt`, `internals/config_snapshot.json`)

| Package | Version |
|---|---|
| python | 3.11.18 |
| torch | 2.11.0+cu128 (CUDA build 12.8, cuDNN 9.19.0) |
| torchvision | 0.26.0+cu128 |
| transformers | 5.26.0 |
| tokenizers | 0.23.3 |
| huggingface_hub | 2.6.0 |
| safetensors | 0.8.0 |
| accelerate | 1.16.0 |
| pillow | 13.0.0 |
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| pyarrow | 26.0.1 |

- Pins chosen by date: newest PyPI release before 2026-12-06 12:00 UTC (`internals/constraints.txt`). 72 packages audited, 2 newer than the cutoff: `httpcore2` 2.18.1, `httpx2` 2.18.1.
- `transformers` upload times (UTC): 5.25.1 on 2 Dec, 5.26.0 on 4 Dec 02:08, 5.27.0 on 7 Dec 17:05, 5.27.1 on 11 Dec.
- Lines changed against 5.26.0:

| File | 5.24.1 | 5.25.0 | 5.25.1 | 5.27.0 | 5.27.1 |
|---|---|---|---|---|---|
| `models/qwen3_vl/modeling_qwen3_vl.py` | 22 | 21 | 21 | 2 | 2 |
| `models/qwen3_vl/processing_qwen3_vl.py` | 47 | 0 | 0 | 0 | 0 |
| `models/qwen2_vl/image_processing_qwen2_vl.py` | 10 | 0 | 0 | 0 | 0 |
| `masking_utils.py` | 204 | 163 | 163 | 35 | 35 |
| `modeling_utils.py` | 145 | 0 | 0 | 7 | 7 |
| `integrations/sdpa_attention.py` | 3 | 0 | 0 | 0 | 0 |

### Model (`internals/config_snapshot.json`)

| Item | Value |
|---|---|
| Model snapshot | `Qwen/Qwen3-VL-4B-Instruct` at `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Classes | `Qwen3VLForConditionalGeneration`, `Qwen3VLModel`, `Qwen3VLTextModel`, `Qwen3VLTextDecoderLayer`, `Qwen3VLTextAttention`, `Qwen3VLVisionModel` |
| Decoder layers × heads | 36 × 32 = 1,152 (8 key-value heads, head dimension 128, hidden size 2,560) |
| Default attention, dtype | `sdpa`, bf16 |
| `set_attn_implementation` | present |
| Image processor | `Qwen2VLImageProcessor`: `size` = `{shortest_edge: 65536, longest_edge: 16777216}`, `patch_size` 16, `merge_size` 2, `temporal_patch_size` 2 |
| Vision tower | depth 24, `deepstack_visual_indexes` [5, 11, 17] |
| Token ids | image 151655, vision start 151652, vision end 151653 |
| Yes ids | `Yes` 9454, `yes` 9693, `YES` 14004 |
| No ids | `No` 2753, `no` 2152, `NO` 8996 |
| Padding side | left |
| Image tokens, 20 parity items | 768 to 832 per photo (grids 32 × 24, 25 × 32, 26 × 32, 32 × 26); sequence length 798 to 866 with no caption |

### Download (`$VLMCTX_SCRATCH/internals/download_manifest.json`)

| Item | Value |
|---|---|
| Dataset `DJPAUL25/vlm_context` | commit `330c072e867600c5cab217380d50082fe550ece8`, last modified 2026-12-11 05:49 UTC |
| Files downloaded | 1,268 files, 608.7 MB: `data/` 359 files, 110.0 MB; `inpaint/` 833 files, 404.3 MB; `outputs/qwen3-vl-4b-instruct/` 76 files, 94.4 MB |
| Missing or wrong size | 0 dataset files, 0 model files |
| My scratch after R0 | 17 GB: env 7.5 GB, model cache 8.3 GB, dataset 0.6 GB |
| Free space on `/insomnia001` | 82 GB before R0, 11 GB after |

### Download checks (`internals/report/download_checks.md`): all pass

| Check | Value |
|---|---|
| `items.jsonl` | 1,332 lines: 666 present, 666 absent, from 343 photos |
| `claims.jsonl` | 350 rows; 7 photos have no Seen segment with a `sam3_prompt` |
| Items rebuilt in memory from `claims.jsonl` | 1,332, 0 differ |
| JPEGs | 350, each the size its items record |
| `erase.jsonl` | 15,785 rows: `orig` 7,673, `erased` 4,056, `control` 4,056 |
| `textonly.jsonl` | 7,673 rows |
| Rows without `wording` and `logodds_capped` | `erase.jsonl` 13,121; `textonly.jsonl` 6,341 (every caption except `asserted`) |
| Round-3 files | `erase_filler.jsonl` 15,960 rows, `gradblur.jsonl` 7,992, `globalblur.jsonl` 15,984, `grey.jsonl` 8,112, `inpaint.jsonl` 2,912, `hardabsent.jsonl` 482 |
| Matched set | 208 items, 78 photos; 4,368 of 4,368 erase rows present |
| Control boxes recomputed against DJ's rows | 666 of 666 present items agree |
| Matched items with `control_overlap` > 0 | 60 of 208 |
| `inpaint/` | 208 `<item>.png`, 208 `<item>_ctrl.png`, 0 size mismatches, 416 masks |
| `hard_absent.jsonl` | 167 lines: 148 `named`, 19 `pushed`; 133 photos |
| `c1` verdicts | 216: `absent` 98, `ambiguous` 85, `present` 33 |
| `d1` verdicts | 78: `yes` 55, `no` 14, `unclear` 9 |
| `c1` verdict of the 208 absent partners | `present` 10, `absent` 25, `ambiguous` 28, unchecked 145 |
| `d1` flag of the 208 matched items | `yes` 55, `no` 14, `unclear` 9, unchecked 130 |
| Matched items that count as failed inpainting | 25 |
| Still yes after the blur, matched set | `none` 0.284, `answer` 0.534 |

DJ's main table recomputed from his files (matched set, mean log-odds). Largest gap to the brief's table: 0.052.

| `cond` | Original | Blurred | Drop | Control drop | Text only, all items, present / absent | Text only, matched and partners, present / absent |
|---|---|---|---|---|---|---|
| `none` | +8.78 | −5.06 | +13.85 | +2.47 | −3.86 / −3.96 | −3.36 / −4.00 |
| `visual` | +6.53 | −5.15 | +11.68 | +2.04 | −5.88 / −13.34 | −6.01 / −14.74 |
| `inferable` | +6.56 | −5.35 | +11.92 | +1.98 | −4.95 / −11.24 | −5.17 / −11.70 |
| `nonvisual` | +7.67 | −4.19 | +11.86 | +1.87 | −4.26 / −12.27 | −4.81 / −13.04 |
| `unrelated` | +3.78 | −7.44 | +11.22 | +2.09 | −12.56 / −12.63 | −11.55 / −13.08 |
| `answer` | +13.79 | +1.21 | +12.57 | +1.55 | +17.30 / n/a | +17.39 / n/a |
| `asserted` | +13.47 | +0.93 | +12.54 | +1.96 | +17.82 / +17.42 | +18.06 / +17.75 |

### Parity A (`internals/report/parity_env.csv`, 120 rows; `internals/parity_items.txt`)

DJ's unmodified `YesNoScorer.score`, one prompt per call, against the same keys in `erase.jsonl`. `diff` = mine − DJ's.

| Done-when | Limit | Value | Result |
|---|---|---|---|
| Rows | 120 | 120 | pass |
| Median absolute difference | 0.15 | 0.1293 | pass |
| Largest absolute difference | 0.5 | 0.9902 | **fail** |

| Statistic | Value |
|---|---|
| Mean absolute difference | 0.1753 |
| 90th percentile | 0.3554 |
| Signed difference, mean and sd | +0.0272, 0.2337 |
| Rows over 0.15, over 0.25, over 0.5 | 52, 30, 6 |
| Answers (sign of log-odds) that differ | 0 of 120 |
| Top token equal | 120 of 120 |

| `cond` | Image | Mean, mine | Mean, DJ | Median abs. diff | Largest abs. diff |
|---|---|---|---|---|---|
| `none` | original | +8.849 | +8.863 | 0.1018 | 0.5943 |
| `none` | blurred | −7.521 | −7.602 | 0.0885 | 0.9902 |
| `nonvisual` | original | +8.488 | +8.472 | 0.1253 | 0.5392 |
| `nonvisual` | blurred | −6.177 | −6.174 | 0.1434 | 0.6661 |
| `answer` | original | +13.523 | +13.434 | 0.1847 | 0.5027 |
| `answer` | blurred | −1.832 | −1.827 | 0.1242 | 0.3525 |

Rows over 0.5:

| Key | Mine | DJ | Diff |
|---|---|---|---|
| `2017689649_A1_P\|none\|erased` | +0.9952 | +0.0050 | +0.9902 |
| `2017689649_A1_P\|nonvisual\|erased` | −2.1922 | −2.8583 | +0.6661 |
| `2017689883_A3_P\|none\|orig` | +4.3284 | +4.9227 | −0.5943 |
| `2017689791_A0_P\|nonvisual\|orig` | +5.7948 | +5.2556 | +0.5392 |
| `2017694579_A1_P\|none\|erased` | +11.5767 | +11.0600 | +0.5167 |
| `2017689883_A0_P\|answer\|orig` | +14.1707 | +13.6680 | +0.5027 |

### Diagnostic: DJ's own batches (`internals/report/parity_env_batched.csv`, 392 rows)

The 49 batches of 8 that hold the 120 parity keys, rebuilt from the row order of `erase.jsonl` with DJ's `make_jobs` and `render_image`, scored with his `YesNoScorer.score`.

| Comparison | Rows | Equal to 4 decimals | Largest absolute difference |
|---|---|---|---|
| My batched score against DJ's, every row of those batches | 392 | 392 | 0.0000 |
| My batched score against DJ's, the 120 parity keys | 120 | 120 | 0.0000 |
| My single-prompt score against my batched score, the 120 parity keys | 120 | n/a | 0.9902 (median 0.1293) |

- `erase.jsonl` row order equals `make_jobs` order for its first 13,121 rows; the 2,664 `asserted` rows follow.
- 49 batches took 75.6 s on the A6000.

## 13 Dec. Decisions from Rach before R1

| Item | Decision |
|---|---|
| Final report due | 20 Dec |
| Text-only column of the section 4 table, and the same numbers in section 4 item 3, R1 step 7 and section 10 | Corrected reference values, not changed predictions. They are now the means over the 208 matched items and their 208 absent partners: `none` −3.36 / −4.00, `visual` −6.01 / −14.74, `inferable` −5.17 / −11.70, `nonvisual` −4.81 / −13.04, `unrelated` −11.55 / −13.08, `answer` +17.39. They were DJ's all-items means (−3.9 / −4.0, +17.3). No predicted range changed |
| Version 3 prediction for E1 | Reworded: under `none`, within the 78 items DJ checked, mean `loss_evidence` on items with `d1` = `yes` (55 items) is less than half its value on items with `d1` = `no` (14 items). Confidence low |
| Parity A | Recorded as failing the 0.5 limit for a known cause: one prompt per call against DJ's batches of 8. The batched replay (392 of 392 rows equal to DJ's) is the environment check. Batch size stays 1 |
| Parity B | Measure the gap between the eager harness and the sdpa single-prompt scores and report it. No limit applied until Rach sets one |
| Disk | No activation caches or hidden states on disk: they stay in GPU memory and are dropped after each item. Only the tables the brief names are written. Stop under 5 GB free on scratch |
| Git | Push `rach/internals` to `origin` after each task |

- `internals/BRIEF.md` was edited at 22:18 EST on 13 Dec, before the first R1 job (22:30) and before any attention edit was run.

### Cache cleaning (job 14401986, `internals/slurm/02_clean_caches.sh`)

| Step | Result |
|---|---|
| `conda clean -a` | nothing to remove (no unused tarballs, index caches, packages, temporary files or log files) |
| `pip cache purge` | 0 files removed; the cache was empty |
| `conda-pkgs` | 202 MB, hard-linked into the env |
| Free space on the scratch fileset (`df` on `$VLMCTX_SCRATCH`, 15 TB shared) | 28 GB before, 28 GB after (29.8 GB by `shutil.disk_usage`) |
| My scratch | 17 GB: `envs` 7.4 GB, `hf` 8.3 GB, `inpaint` 389 MB, `conda-pkgs` 202 MB, `data` 108 MB, `outputs` 91 MB |
| Removed by hand | `$VLMCTX_SCRATCH/tmp/tf_src`, 405 MB of unpacked `transformers` wheels from R0 |

## 13 Dec. R1: harness, unit tests, Parity B, E0

### Jobs (all on one RTX A6000, partition `short`; `internals/slurm/gpu_py.sh` now asks for `gpu:A6000:1`)

| Job | What | State | Time | Node |
|---|---|---|---|---|
| 14401986 | `internals/slurm/02_clean_caches.sh` | completed | 03:57 | ins043 |
| 14402222 | `internals/scripts/r1_layout.py` | completed | 01:34 | ins070 |
| 14402223 | `internals/tests/test_harness.py`, first version | failed on my extra check 11 as first written (2 of 6 items); tests 1 to 8 passed | 01:33 | ins091 |
| 14402224 | `internals/scripts/r1_parity_harness.py` | completed | 02:09 | ins091 |
| 14402280 | `internals/tests/test_harness.py`, check 11 replaced, check 12 added | completed, all pass | 00:47 | ins091 |
| 14402281 | `internals/scripts/r1_layout.py`, with the reasons for invalid control sets | completed | 01:22 | ins069 |
| 14402282 | `internals/scripts/r1_e0.py`, first summary | completed, Done-when met | 07:13 | ins091 |
| 14402344 | `internals/tests/test_harness.py`, final: score printing removed, check 13 added | completed, all pass | 00:57 | ins091 |
| 14402345 | `internals/scripts/r1_e0.py`, final summary; every score summary shared with job 14402282 is equal to 4 decimals (timing aside) | completed, Done-when met | 07:16 | ins091 |

### Harness (`internals/harness.py`)

| Item | Value |
|---|---|
| Loading | DJ's `YesNoScorer()`, then `scorer.model.set_attn_implementation({"text_config": "eager", "vision_config": "sdpa"})` |
| Attention after loading | language model `eager`, vision tower `sdpa` |
| Brief 8.1 as written, `set_attn_implementation("eager")` | also switches the vision tower to `eager`; available as `load(attn="eager")`; measured in Parity B |
| Mask in the hook | `torch.bfloat16`, shape `(1, 1, S, S)`, values 0 and `torch.finfo(torch.bfloat16).min` |
| Weights returned by `self_attn` | `torch.bfloat16`: softmax in float32, then cast (`modeling_qwen3_vl.py` line 233) |
| Edits | forward pre-hook with keywords on `layers[i].self_attn`; `-inf` writes `finfo.min`; `log(alpha)` is added to a float32 copy of the mask |
| Patches | forward pre-hook on each decoder layer; donor's layer inputs held on the GPU, 36 tensors of `(positions, 2560)` in bf16 |
| Written to disk by the harness | nothing |

### Unit tests (`internals/tests/test_harness.py`, jobs 14402280 and 14402344, same values; six parity items, grids 26 × 32, 32 × 26, 25 × 32, 32 × 24)

| Test | Result | Largest value over the items |
|---|---|---|
| 1. Mask in the hook is float, `(1, 1, S, S)`, causal, 0 or `finfo.min` | pass, 6 of 6 | dtype bf16 |
| 2a. Blocked entries exactly 0 under K-full(evidence), in the returned weights and in the float32 weights | pass, 6 of 6 | 0 |
| 2b. Each row sums to 1 within 1e-3, float32 weights before the cast | pass, 6 of 6 | 8.3e-7 |
| 2c. The same row sums on the returned bf16 weights (the brief's wording) | over the 1e-3 limit, with and without an edit | 3.34e-3 with K-full(evidence), 3.34e-3 with no edit; rounding bound 2^-8 = 3.9e-3 |
| 2 again under `answer`, K-cap with K-full(evidence) | pass, 6 of 6 | blocked 0; rows 8.3e-7 in float32, 3.22e-3 in bf16 |
| 3a. Edit with an empty target set reproduces clean `ld` within 1e-4 | pass, 6 of 6 | 0 |
| 3b. Edit with `value = log(1)` reproduces clean `ld` within 1e-4 | pass, 6 of 6 | 0 |
| 4. Edit on layer 12, head 5 leaves the other 31 heads' weights equal | pass, 6 of 6 | change 0; head 5's weight on the blocked edges, summed over the source rows: 0 after, 0.002 to 0.356 before |
| 5. Under K-full(all), a grey image or another photo changes `ld` by less than 1e-3 | pass, 6 of 6 | 0 |
| 6a. Image tokens = rows × cols | pass, 6 of 6 | 768 to 832 tokens |
| 6b. Synthetic image: `pixel_values` order is `k -> (k // cols, k % cols)` | pass, 4 grid shapes | deviation 0 |
| 7. Patching a run with its own cache reproduces clean `ld` within 1e-3 | pass, 6 of 6 | 0 |
| 8. Patching every image position from the blurred run reproduces that run within 0.05 | pass, 6 of 6 | 0 |
| 9, extra. Reusing the vision tower's output gives the same `ld`, clean and under K-full(evidence) | pass, 6 of 6 | 0 |
| 10, extra. The clean pass equals `YesNoScorer.score` on the same model | pass, 6 of 6 | equal to 4 decimals |
| 11, extra. Pixels changed by DJ's blur: no token outside the boxes (4-pixel margin), at least 90% of E's tokens changed | pass, 6 of 6 | 0 tokens outside; share of E changed 1.000 |
| 12, extra. `value = log(0.25)` gives `alpha * w / (1 - (1 - alpha) * mass)` in layer 0 | pass, 6 of 6 | error 3.3e-7; rows of other sources unchanged |
| 13, extra. K-full, K-direct and K-cap run on every target set and give a finite score | pass, 6 of 6 (job 14402344) | scores not printed |

- Check 11 as first written (job 14402223): AUROC above 0.75 for the change in the vision tower's output under the blur, as a classifier of membership in E. Values: 0.669, 0.909, 0.973, 0.963, 0.704, 0.991. The two under 0.75 are the items whose boxes cover 58% and 76% of the image.
- Mean change of the vision tower's output outside E, as a share of the mean change inside E, same six items: 0.75, 0.42, 0.20, 0.35, 0.74, 0.14.
- The logs of jobs 14402223 and 14402280 also print K-full, K-direct and K-cap scores for the six items. Those lines are removed from the test file and the numbers are not recorded here; the run that measures them is R2.

### Positions and token sets (`internals/scripts/r1_layout.py`, job 14402281)

`positions()` passed every assert on 2,704 prompts: 208 matched items × 7 captions and 208 absent partners × 6 captions.

| Kind | `cond` | n | Sequence length | Caption tokens | Question tokens | `xq_pos` tokens | Items with empty `xc_pos` |
|---|---|---|---|---|---|---|---|
| present | `none` | 208 | 702 to 1,056 | 0 | 9 to 15 | 1 to 7 | 208 |
| present | `visual` | 208 | 719 to 1,063 | 6 to 82, median 19 | 9 to 15 | 1 to 7 | 208 |
| present | `inferable` | 208 | 724 to 1,064 | 6 to 51, median 16 | 9 to 15 | 1 to 7 | 208 |
| present | `unrelated` | 208 | 719 to 1,068 | 6 to 89, median 19 | 9 to 15 | 1 to 7 | 208 |
| present | `nonvisual` | 208 | 744 to 1,136 | 8 to 204, median 47 | 9 to 15 | 1 to 7 | 208 |
| present | `answer` | 208 | 708 to 1,064 | 6 to 32, median 10 | 9 to 15 | 1 to 7 | 6 |
| present | `asserted` | 208 | 708 to 1,064 | 6 to 12, median 8 | 9 to 15 | 1 to 7 | 0 |
| absent | `none` | 208 | 703 to 1,058 | 0 | 9 to 15 | 1 to 7 | 208 |
| absent | `visual` | 208 | 741 to 1,071 | 12 to 89, median 32 | 9 to 15 | 1 to 7 | 208 |
| absent | `inferable` | 208 | 725 to 1,066 | 7 to 51, median 18 | 9 to 15 | 1 to 7 | 208 |
| absent | `unrelated` | 208 | 715 to 1,083 | 6 to 109, median 17 | 9 to 15 | 1 to 7 | 208 |
| absent | `nonvisual` | 208 | 753 to 1,155 | 12 to 204, median 58 | 9 to 15 | 1 to 7 | 208 |
| absent | `asserted` | 208 | 710 to 1,068 | 6 to 12, median 8 | 9 to 15 | 1 to 7 | 0 |

- `tail_pos` is 5 tokens in every prompt: `<|im_end|>`, `\n`, `<|im_start|>`, `assistant`, `\n`.
- With a caption, its last token also holds the newline before `Question` (for example `.\n`) in 2,288 of 2,288 prompts. It starts inside the caption, so it counts as a caption token.

| Token sets, 208 matched items | Value |
|---|---|
| Grid shapes (rows × cols) | 14: 26 × 32 (91 items), 25 × 32 (36), 32 × 26 (22), 24 × 32 (14), 23 × 32 (10), 32 × 31 (8), 22 × 32 (7), 32 × 24 (5), 32 × 30 (3), 32 × 25 (3), 21 × 32 (3), 27 × 32 (2), 32 × 32 (2), 32 × 29 (2) |
| `n_evidence_tokens` | 1 to 784, median 107.5 |
| E as a share of the image tokens | 0.001 to 0.894, median 0.129 |
| `box_area` | 0.001 to 0.931, median 0.130 |
| Items where no cell reaches 50% (largest-share cell used) | 1 |
| `ctrl1` valid | 136 of 208 |
| `ctrl2` valid | 162 of 208, 22 of them on a later suffix |
| `ctrl3` valid | 162 of 208, 25 of them on a later suffix |
| Size of a valid control set over the size of E | 0.80 to 1.25, median 1.00 |
| Valid control sets per item | 3 for 136 items, 2 for 26, none for 46 |
| Invalid `ctrl1`: under 0.8 of E, over 1.25 of E | 57, 15 |
| Invalid `ctrl2`: under, over | 39, 7 |
| Invalid `ctrl3`: under, over | 39, 7 |
| Items with invalid `ctrl1` whose `control_overlap` in DJ's rows is above 0 | 44 of 72 (60 of all 208 have it above 0) |
| Items whose boxes cover over half the image | 32 |
| Items whose boxes overlap each other (summed box area over 1.05 times the union) | 27 |
| The 46 items with no valid control set | 32 with boxes over half the image, 7 with boxes that overlap each other, 7 neither |
| `ctrl1` boxes against `control_boxes` in DJ's erase rows | equal for 20 of 20 parity items |

Overlays: 12 random matched items, seed 0, in `$VLMCTX_SCRATCH/internals/figs/overlays/` (1.8 MB) and on one sheet, `internals/report/box_overlays.jpg`.

| Eye check of the overlays, before E0 | Value |
|---|---|
| Looked at | the sheet of 12, and the single overlays of `2017866370_A2_P` and `2017871871_A4_P` |
| Items whose chosen cells fill the drawn boxes | 12 of 12 |
| Cell choice recomputed by hand | `2017871871_A4_P`, box `[0.37, 0.11, 0.49, 0.15]` on a 25 × 32 grid: row 3, columns 12 to 15, shares 0.75, 0.75, 0.75, 0.51; 4 cells, as drawn |
| Items of the 12 with no valid control set | 3: `2017868126_A0_P` (two boxes, one inside the other; control area 1.6 times the union), `2017692068_A0_P` (`box_area` 0.76), `2017800133_A1_P` (`box_area` 0.85) |
| Items of the 12 with `ctrl1` invalid and `ctrl2`, `ctrl3` valid | 3: `2017871778_A1_P`, `2017877283_A0_P`, `2017866370_A2_P` |

### Parity B (`internals/scripts/r1_parity_harness.py`, job 14402224; `internals/report/parity_harness.csv`, 120 rows)

The 120 parity keys through the harness with no edit. Absolute difference in log-odds; signed difference = first minus second. No limit applied (decision above).

| Comparison | Median | Mean | 90th pct. | Largest | Signed mean | sd | Over 0.15 | Over 0.5 | Answers that differ |
|---|---|---|---|---|---|---|---|---|---|
| Harness under `sdpa` against Parity A (code check) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 |
| Eager harness (language model eager, vision tower sdpa) against Parity A | 0.1528 | 0.1730 | 0.3489 | 0.5763 | +0.0127 | 0.2120 | 63 | 1 | 1 |
| Eager everywhere (brief 8.1 as written) against Parity A | 0.1460 | 0.1866 | 0.3926 | 0.6615 | +0.0052 | 0.2358 | 59 | 5 | 0 |
| Eager everywhere against the eager harness | 0.1814 | 0.2140 | 0.4662 | 0.6948 | −0.0075 | 0.2704 | 71 | 10 | 1 |
| Eager harness, second run against the first | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 |
| Eager harness against DJ's published scores (batches of 8) | 0.1614 | 0.2051 | 0.4206 | 0.9836 | +0.0399 | 0.2631 | 62 | 8 | 1 |
| Parity A against DJ's published scores, from R0 | 0.1293 | 0.1753 | 0.3554 | 0.9902 | +0.0272 | 0.2337 | 52 | 6 | 0 |

| Against the R0 limits, if they were applied to the eager harness | Limit | Value |
|---|---|---|
| Rows | 120 | 120 |
| Median absolute difference | 0.15 | 0.1528 |
| Largest absolute difference | 0.5 | 0.5763 |

| `cond` | Image | Mean, eager harness | Mean, Parity A | Median abs. diff | Largest abs. diff |
|---|---|---|---|---|---|
| `none` | original | +8.872 | +8.849 | 0.1714 | 0.3922 |
| `none` | blurred | −7.511 | −7.521 | 0.0864 | 0.4669 |
| `nonvisual` | original | +8.542 | +8.488 | 0.1345 | 0.4218 |
| `nonvisual` | blurred | −6.147 | −6.177 | 0.1961 | 0.5763 |
| `answer` | original | +13.461 | +13.523 | 0.1614 | 0.4910 |
| `answer` | blurred | −1.813 | −1.832 | 0.1965 | 0.4623 |

- The one answer that differs: `2017690018_A1_P|answer|erased`, +0.1581 in Parity A, −0.0358 in the eager harness, +0.0636 in DJ's file.
- The one row over 0.5: `2017693120_A1_P|nonvisual|erased`, +12.2506 in Parity A, +11.6743 in the eager harness.
- Top token equal under the eager harness and under `sdpa`: 119 of 120.

### Timing (A6000, batch size 1, bf16; `internals/scripts/r1_e0.py`)

| Measurement | Passes per second |
|---|---|
| 100 passes with K-full(evidence), 20 parity items under `none`, inputs built beforehand | 4.90 (4.95 in job 14402282) |
| The same with the vision tower's output reused | 6.72 (6.77) |
| 100 clean passes | 5.02 (5.07) |
| E0, 1,644 passes with input building | 4.67 (4.58) |
| Parity B, 120 clean passes: `sdpa`, eager harness, eager everywhere | 6.39, 4.94, 2.71 |

- Building one input (open the photo, run the processor): 0.04 s. Mean sequence length of the timed prompts: 849.
- R2's 21,000 passes at 4.90 per second: 71 minutes. At 6.72 per second: 52 minutes.

### E0 (`internals/scripts/r1_e0.py`, job 14402345; `internals/report/e0.json`)

208 matched present items under `none`, `answer` and `asserted`; 198 absent partners under `none` (10 left out, `c1` = `present`; of the 198, `c1` is `absent` for 25, `ambiguous` for 28, unchecked for 145); 78 photos; 1,644 passes. K-full(all): no position after the image can read an image token, in any layer or head. Brackets are 95% intervals, bootstrap over photos, 10,000 resamples, seed 0.

| Balanced accuracy under `none` | Value | Yes rate, present | No rate, absent |
|---|---|---|---|
| Harness, clean | 0.858 [0.825, 0.890] | 0.817 | 0.899 |
| Harness, K-full(all) | 0.545 [0.500, 0.587] | 0.433 | 0.657 |
| DJ, original image | 0.858 [0.825, 0.890] | 0.822 | 0.894 |
| DJ, text only | 0.542 [0.516, 0.569] | 0.130 | 0.955 |
| DJ, blank grey image | 0.502 [0.495, 0.511] | 0.010 | 0.995 |
| Harness, clean, without the 28 `ambiguous` partners | 0.900 [0.871, 0.926] | 0.817 | 0.982 |
| Harness, K-full(all), without the 28 `ambiguous` partners | 0.561 [0.515, 0.603] | 0.433 | 0.688 |

Done when, knocked-out balanced accuracy under `none` between 0.40 and 0.60: 0.545, met.

Mean log-odds. `loss_all` = `ld_clean` − `ld_ko_all`, same item. DJ's columns are his scores for the same items.

| Cell | n | `ld_clean` | `ld_ko_all` | `loss_all` | DJ, text only | `ld_ko_all` − DJ text only | DJ, blank grey image |
|---|---|---|---|---|---|---|---|
| `none`, present | 208 | +8.79 | −0.51 [−0.76, −0.28] | +9.30 [7.96, 10.71] | −3.36 | +2.85 [2.58, 3.12] | −12.86 |
| `none`, absent | 198 | −13.79 | −1.22 [−1.58, −0.87] | −12.57 [−13.69, −11.43] | −4.10 | +2.88 [2.63, 3.12] | −13.66 |
| `none`, pooled | 406 | −2.22 | −0.86 [−1.08, −0.65] | −1.37 [−2.24, −0.48] | −3.72 | +2.87 [2.69, 3.04] | −13.25 |
| `answer`, present | 208 | +13.86 | +11.97 [11.26, 12.66] | +1.89 [0.74, 3.11] | +17.39 | −5.43 [−5.90, −4.96] | not run by DJ |
| `asserted`, present | 208 | +13.52 | +10.83 [10.36, 11.29] | +2.69 [1.54, 3.88] | +18.06 | −7.23 [−7.55, −6.91] | −8.98 |

| Correlation of `ld_ko_all` with DJ's text-only score, per item | Spearman | Pearson |
|---|---|---|
| `none`, present | 0.747 [0.671, 0.807] | 0.754 [0.685, 0.812] |
| `none`, absent | 0.670 [0.569, 0.754] | 0.735 [0.639, 0.804] |
| `none`, pooled | 0.717 [0.664, 0.762] | 0.746 [0.703, 0.782] |
| `answer`, present | 0.854 [0.806, 0.888] | 0.869 [0.834, 0.897] |
| `asserted`, present | 0.818 [0.766, 0.859] | 0.856 [0.818, 0.887] |

| Items answering yes | Clean | K-full(all) | Yes to no | No to yes | DJ, text only | DJ, blank grey image |
|---|---|---|---|---|---|---|
| `none`, present | 170 of 208 (0.817) | 90 of 208 (0.433) | 86 | 6 | 27 of 208 (0.130) | 2 of 208 (0.010) |
| `none`, absent | 20 of 198 (0.101) | 68 of 198 (0.343) | 7 | 55 | 9 of 198 (0.045) | 1 of 198 (0.005) |
| `answer`, present | 194 of 208 (0.933) | 205 of 208 (0.986) | 2 | 13 | 204 of 208 (0.981) | not run by DJ |
| `asserted`, present | 193 of 208 (0.928) | 207 of 208 (0.995) | 1 | 15 | 208 of 208 (1.000) | 10 of 208 (0.048) |

Q4. The caption's push: the score under the caption minus the score under `none`, same item, 208 present items.

| Image | `answer` | `asserted` |
|---|---|---|
| Knocked out, K-full(all) | +12.48 [11.85, 13.10] | +11.35 [10.96, 11.72] |
| Readable, harness | +5.06 [4.44, 5.70] | +4.73 [4.26, 5.23] |
| Readable, DJ's original-image scores | +5.00 [4.39, 5.64] | +4.68 [4.21, 5.19] |
| None in the prompt, DJ's text-only scores | +20.75 [19.96, 21.52] | +21.43 [21.01, 21.83] |
| Blank grey image, DJ's scores | not run by DJ | +3.88 [3.58, 4.19] |

- Top token not yes or no: 0 of 822 knocked-out runs, 0 of 822 clean runs. Top tokens of the knocked-out runs: `yes` 570, `no` 252.

E0 rows of the predictions (brief section 10), predicted against measured:

| Row | Predicted | Measured |
|---|---|---|
| Version 1, E0: balanced accuracy, all-image knockout, no caption | near 50% | 54.5% [50.0, 58.7] |
| Version 1, E0: cost of the same knockout under an answer-stating caption | almost nothing | `loss_all` +1.89 [0.74, 3.11] under `answer`, +2.69 [1.54, 3.88] under `asserted`; items answering yes 194 to 205 and 193 to 207 of 208 |
| Version 2, E0: balanced accuracy | 45 to 55% | 54.5% [50.0, 58.7] |
| Version 2, E0: mean LD against DJ's text-only mean, same items | within 2 | +2.85 [2.58, 3.12] present, +2.88 [2.63, 3.12] absent |
| Version 2, E0 and Q4: mean `ld_ko_all` under `answer`, present items | at least +12; below +8 would mean the image's presence alone discounts the caption | +11.97 [11.26, 12.66] |
| Version 2, validation: Spearman of `ld_ko_all` with DJ's text-only score under `none` | above 0.7 | 0.747 [0.671, 0.807] present, 0.670 [0.569, 0.754] absent |
| Version 1, B1: correlation of no-image LD with text predictability from all-image knockout | above 0.8 | Pearson 0.754 and 0.735 under `none`, 0.869 under `answer`, 0.856 under `asserted`; the other captions are R2's |

Free space on scratch after R1: 29.1 GB. R1 wrote 12 overlay JPEGs (1.8 MB) to scratch and nothing else.

## 14 Dec. Decisions from Rach before R2

R1 accepted.

| Item | Decision |
|---|---|
| Unit test 2 | Row sums are checked on the float32 weights. The weights that `self_attn` returns, and that the model multiplies the values by, are that softmax cast to bf16; their rows are off by up to 3.3e-3 with or without an edit (rounding bound 2^-8 = 3.9e-3) |
| Parity B | Recorded as a measured kernel gap, eager against `sdpa` in bf16: median 0.1528, largest 0.5763 over 120 keys. No limit |
| Attention | Eager in the language model only, vision tower on `sdpa`, as DJ ran it. Brief 8.1 changed to say so. Every clean baseline in R2 comes from this harness |
| Control sets | Rule kept. The 46 items with no valid control set stay out of D. New column `ctrl_status`: `ok`, `big_box`, `overlapping_boxes`, `other`. Every pass still runs on them. E1 and E2 are reported two ways: D on items with a valid control set, and `loss_evidence` on all 208 |
| Predictions | Versions 1 to 3 frozen as they stood in the brief. Version 4 added. `internals/predictions.md` committed and pushed as `494991a` at 00:06 EST on 14 Dec, before any R2 pass |
| R2, added passes | On DJ's blurred image (`perturb.blur_boxes(img, it["boxes"])`), for each matched present item and caption: `ld_blur` (no edit), `ld_blur_ko_evidence` (K-full on the evidence tokens), `ld_blur_ko_allbut` (K-full on every image token outside the evidence set). On 5 items, K-full(all) on the blurred image must equal `ld_ko_all` within 1e-3 |
| R2, added columns | `support_all = ld_clean − ld_ko_all`, `veto_all = ld_ko_all − ld_blur`, `drop_h = ld_clean − ld_blur` |
| R2, added report | Per caption with intervals, on all matched items and on the primary set: mean `support_all`, `veto_all` and `drop_h` beside DJ's drop. Two 2 × 2 tables of means, original image and blurred image: box readable or blocked by rest readable or blocked. Figure `fig_support_veto.png` |
| R2, gates | Stop only if D's interval under `none` includes 0. The ratios of mean `loss_evidence` to mean `support_all` and to mean `dj_drop` are reported and not gated |
| R2, sets | Item and photo counts printed after each filter. If the primary present set has fewer than 50 photos: one item per photo from all of them, split in half into discovery and held-out |
| R2, running | Resumable Slurm jobs. Free scratch stays above 5 GB |

`ctrl_status`, as coded in `internals/harness.py` (the counts of R1: 162, 32, 7, 7):

| Value | Rule |
|---|---|
| `ok` | at least one valid control set |
| `big_box` | none valid, and `box_area` above 0.5 |
| `overlapping_boxes` | none valid, `box_area` at most 0.5, and the boxes' summed area above 1.05 times the area of their union |
| `other` | none valid, and neither of the above |

## 14 Dec. R2 run: stopped after 12 items by a full scratch fileset

No R2 result is reported from this entry. The predictions were committed and pushed (`494991a`, 00:06 EST) before the first pass.

| Job | What | Result |
|---|---|---|
| 14402988 | `r2_run.py --limit 2`, to a temporary table, RTX A6000 (ins094) | completed: 235 passes in 43 s, 5.46 passes per second; table checks passed; K-full(all) on the blurred image against `ld_ko_all`, 14 rows: largest gap 0.0 |
| 14402989 | the same with `--limit 3`, resuming | completed: 26 rows read back, 1 item run, 128 passes. The temporary table was deleted |
| 14403005 | `r2_run.py`, 208 items, RTX A6000 (ins094), started 00:14:08 | failed at 00:19:28 with `OSError: [Errno 122] Disk quota exceeded` while writing the table after 16 items. 6.00 passes per second up to then |
| 14403068, 14403108 | `r2_analyze.py --partial`, tests of the analysis code on the saved rows | completed. Their output is not a result |

State of `$VLMCTX_SCRATCH/internals/results/knockout.parquet`: 156 of 2,704 rows (12 of 208 items with their partners), raw pass columns only.

Scratch is the department's `edu` fileset. `df` is `df $VLMCTX_SCRATCH`; the quota lines are `mmlsquota -j edu --block-size M insomnia`.

| Time (EST) | `df` free | Used of limit | In doubt | Limit less used less in doubt | Note |
|---|---|---|---|---|---|
| 13 Dec, after R1 | 29.1 GB | | | | |
| 14 Dec 00:10 | 11.6 GB | | | | |
| 14 Dec 00:18 | 11.4 GB | | | | table written, 12 items |
| 14 Dec 00:19 | | | | | write refused, job 14403005 failed |
| 14 Dec 00:27 | 10,480 MB | 15,718,153 of 15,728,640 MB | 10,484 MB | 3 MB | three 2 MB test writes from a compute node (ins095) all refused: `Disk quota exceeded` |
| 14 Dec 00:31 | 10,480 MB | 15,718,153 of 15,728,640 MB | 10,484 MB | 3 MB | |

| What uses the fileset | Size |
|---|---|
| this project: `envs` 7.4 GB, `hf` 8.3 GB, `data` 105 MB, `outputs` 91 MB, `internals` 1.9 MB | about 16 GB |
| Rach's user total on `edu` | 91.85 GB |
| group `somedu` on `edu` | 13.13 TB |
| files in the fileset | 47,987,360 of 50,000,000 |

Changes made because of this:

| File | Change |
|---|---|
| `internals/harness.py` | `free_gb()` is now `df` free less the fileset quota in doubt (read with `mmlsquota`), so `require_free_space()` stops a job before it writes. It read 0.0 GB from a compute node at 00:34 |
| `internals/scripts/r2_run.py` | a refused write stops the job with a message and leaves the last good table in place |

Check on K-cap from the 12 saved items (a harness check, not a result): for 17 pairs of captions of one item with the same number of caption tokens, `ld_kc` differs by 0.0000. With the caption blocked, only its length reaches the answer.

Queued at 00:36 so that the run restarts only when scratch has room:

| Job | What | State at 00:36 |
|---|---|---|
| 14403158 | `internals/slurm/wait_for_scratch.sh`: reads the fileset quota every 2 minutes, exits 0 once 6,144 MiB is free (limit less used less in doubt) on three polls in a row, gives up after 11.5 h. Writes nothing to scratch | running; first poll 3 MiB |
| 14403159 | `r2_run.py`, submitted with `--dependency=afterok:14403158 --kill-on-invalid-dep=yes` | pending. It resumes from the 12 saved items and checks free space before every write |

## 14 Dec. Decision from Rach: outputs move to home, scratch is read-only

| Item | Decision | Done |
|---|---|---|
| Queued jobs | cancel 14403158 and 14403159 | cancelled at 01:24. The wait job ran 47 min 41 s; it read 3 MiB free at 00:36 and 13 MiB at 01:06 |
| Results root | every table to `internals/results/`, every figure to `internals/report/`, in the repo in home; one variable for the root | `RESULTS_ROOT` in `internals/harness.py`; `RESULTS` and `FIGS` derive from it |
| Scratch | read-only for this project: the env, the model cache and DJ's data are read from it, nothing is written | `internals/slurm/env.sh`: `HF_HUB_CACHE` is the model snapshot on scratch, `HF_HOME` is the job's folder on the node, `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1` |
| Free-space check | on the home quota: stop before a write if under 5 GB is free. No scratch check for jobs that write only to home | `harness.free_gb()` takes the smaller of `df` and the user's home quota less what is used and in doubt |
| Saved rows | copy the 156 rows, test a 2 MB write from a compute node, resubmit | copied, byte-identical (`cmp`); test passed on ins096; run resubmitted as job 14403449 |
| Backup | commit each finished table once its task's Done-when checks pass and if it is under 10 MB. Partial checkpoints stay uncommitted | |
| Packages | if a task needs a package the env lacks, stop and tell Rach | |
| Figure | the layout of `fig_support_veto.png` for a negative veto is accepted | |
| Folder sizes | list the folders directly under `/insomnia001/depts/edu/users/ryc2126/` by size, read only | job 14403450 |

Brief section 7 rule 3 now states this, with the reason.

Where a job writes, from `internals/scripts/check_writes.py` on a compute node (srun job 14403443, ins096, 01:27):

| What | Where |
|---|---|
| tables | `~/vlm_context/internals/results` |
| figures and summaries | `~/vlm_context/internals/report` |
| Slurm logs | `~/vlm_context/logs` |
| temporary files | `/local/slurm-job-<id>` on the node |
| `HF_HOME` (assets, token path, xet, modules) | `/local/slurm-job-<id>/hf_home_<user>` on the node |
| matplotlib config and cache | `~/.config/matplotlib`, `~/.cache/matplotlib` |
| torch hub folder | `~/.cache/torch/hub` |
| read only, on scratch | model cache `hf/hub`, conda env `envs/vlm`, `data`, `outputs/qwen3-vl-4b-instruct` |
| `HF_HUB_OFFLINE`, `sys.dont_write_bytecode` | True, True |
| home quota | 475 MiB used of 51,200 MiB, 1,117 MiB in doubt: 52.0 GB free against the 5 GB limit |
| 2 MB file in `internals/results/` | written and deleted |
| processor loaded from the cache with the Hub offline | yes |
| `internals/results/knockout.parquet` read back | 156 rows, 24 items (12 present, 12 absent) |

## 14 Dec. R2: main knockout run (E1, E2, E3, E3b, support and veto)

### Jobs

| Job | What | Node | Elapsed | Result |
|---|---|---|---|---|
| 14403449 | `internals/scripts/r2_run.py`, resumed from the 12 saved items (156 rows), writing to `internals/results/` in home | ins091, RTX A6000 | 1 h 0 min 58 s | `R2 RUN OK`: 22,631 passes for 196 items and their partners in 3,634 s (6.23 per second), 1.9 GB of memory; 2,704 rows |
| 14403698 | `internals/scripts/r2_analyze.py` | ins096, CPU | 1 min 45 s | `R2 ANALYSIS OK`; every table below is from this job |
| 14403699 | `find $VLMCTX_SCRATCH -newer logs/.scratch_marker` (marker touched at 01:26:49, before the first job that wrote to home) | ins095 | 17 s | 0 of 64,193 entries on scratch changed |
| 14403450 | `du` of each folder directly under `/insomnia001/depts/edu/users/ryc2126/`, read only | ins096 | 41 s | list at the end of this entry |

The queued run asked for 3 h and 24 GB and was planned to start at 03:17. At 01:30 its request was lowered to 1 h 30 min and 12 GB (`scontrol update`), and it started at once on ins091.

### Outputs

| File | Size | Committed |
|---|---|---|
| `internals/results/knockout.parquet` | 506,888 bytes; 2,704 rows, 62 columns | yes, as a backup (under 10 MB, Done-when checks passed) |
| `internals/report/knockout_summary.csv` | 1,382 rows: every mean, share, ratio and Spearman below with its interval | yes |
| `internals/report/fig_D_by_caption.png`, `fig_D_vs_textpred.png`, `fig_additivity.png`, `fig_support_veto.png` | | yes |
| `internals/heads_split.json` | 25 discovery and 25 held-out items | yes |

### Done-when checks and gate

| Check | Result |
|---|---|
| one row per item and available caption | passed: 2,704 rows, 1,456 present (208 items x 7 captions) and 1,248 absent (208 partners x 6 captions) |
| no missing value in a column that applies | passed: 0 missing |
| K-full(all) on the blurred image equals `ld_ko_all` within 1e-3, on 5 items | passed: 35 rows, largest gap 0.000000 |
| clean score with the vision-tower output reused equals the score without reuse within 1e-4 | passed on every item and image (asserted in the run) |
| mean `ld_clean` and `ld_ko_all` under `none`, `answer` and `asserted` against `e0.json` | passed: within 0.002 |
| the script prints the gate values | passed (table "Gate values" below) |
| gate: stop only if the interval of D under `none` includes 0 | passed: +7.34 [+5.73, +9.13] on the primary set |
| primary set has at least 50 photos | yes: 55 photos, so the split is drawn as in the brief |
| nothing written to scratch | passed: 0 entries changed |
| free space in home after the run | 51.5 GB |

Intervals are 95% percentile intervals from 10,000 resamples of photos (`lccn`), paired within item. Not run: brief step 14 (the other 458 present items).

Recheck (job 14403712, pandas only, from the raw columns of the committed table, without `analysis.py` or `r2_analyze.py`): the set counts (208, 170, 131, 88 items; 55 photos), and for all matched items and the primary set the eight cell means under `none`, mean `loss_evidence`, D, the flip share, and under `none`, `answer` and `asserted` the means of `support_all`, `veto_all`, `drop_h`, `relay`, C, `interaction` and `ld_blur_ko_evidence - ld_blur_ko_allbut` all equal the tables below to the digits printed. File sha256 begins `3f44f2b7153c4455`.

### Done-when checks on the table

| Check | Result |
|---|---|
| rows | 2704: 1456 present (208 items x 7 captions), 1248 absent (208 partners x 6 captions) |
| one row per item and available caption | yes |
| missing values in a column that applies | 0 |
| `ld_ko_ctrl1`, `ld_ko_ctrl2`, `ld_ko_ctrl3` present | 136, 162, 162 items |
| D defined | 1134 rows (162 items) |
| `relay` defined (`loss_evidence > 0.5`) | 1131 of 1456 rows |
| K-full(all) on the blurred image against `ld_ko_all` | 5 items, 35 rows, largest gap 0.000000 |
| top token not yes or no, clean | 0 of 2704 |
| top token not yes or no, K-full(all) | 0 of 2704 |

### Analysis sets: count after each filter

| Filter | Count |
|---|---|
| matched present items | 208 items, 78 photos |
| with `ld_clean > 0` under `none` | 170 items, 75 photos |
| and at least one valid control set: present, all | 131 items, 68 photos |
| and `d1` not `yes`: present, primary | 88 items, 55 photos |
| matched items with at least one valid control set (no other filter) | 162 items, 74 photos |
| absent partners | 208 items, 78 photos |
| with `c1` not `present`: absent | 198 items, 77 photos |
| and `c1` not `ambiguous` | 170 items, 75 photos |

### Flags on the 208 matched present items

| Flag | Counts |
|---|---|
| `ctrl_status` | ok 162, big_box 32, other 7, overlapping_boxes 7 |
| `d1` | unchecked 130, yes 55, no 14, unclear 9 |
| `d1` within present, all | unchecked 70, yes 43, no 12, unclear 6 |
| `c1` of the absent partners | unchecked 145, ambiguous 28, absent 25, present 10 |

### E1, under `none`: mean loss in log-odds

| Set | Count | `loss_evidence` | `loss_ctrl` | D | `loss_all` | `loss_allbut` | Share with `loss_allbut > loss_evidence` |
|---|---|---|---|---|---|---|---|
| present, primary | 88 items, 55 photos | +7.19 [+5.71, +8.84] | -0.15 [-0.37, +0.05] | +7.34 [+5.73, +9.13] | +12.16 [+10.67, +13.73] | -0.35 [-1.37, +0.69] | 20.5% [12.0, 29.2] |
| present, all | 131 items, 68 photos | +5.90 [+4.76, +7.14] | -0.16 [-0.31, -0.01] | +6.05 [+4.85, +7.38] | +11.58 [+10.37, +12.88] | -0.09 [-1.03, +0.87] | 26.7% [18.4, 35.5] |
| items with a valid control set | 162 items, 74 photos | +5.19 [+4.26, +6.20] | -0.11 [-0.26, +0.03] | +5.30 [+4.34, +6.38] | +8.73 [+7.30, +10.24] | -0.75 [-1.65, +0.14] | 26.5% [19.1, 33.9] |
| all matched items | 208 items, 78 photos | +5.47 [+4.64, +6.34] | n/a | n/a | +9.30 [+7.96, +10.71] | -0.58 [-1.31, +0.16] | 25.0% [18.7, 31.8] |

### E1, under `none`: share of yes answers that turn to no

| Set | Count | K-full(evidence) | K-full(control), mean over valid sets | K-full(ctrl1), items with a valid ctrl1 | K-full(all) | K-full(allbut) |
|---|---|---|---|---|---|---|
| present, primary | 88 items, 55 photos | 35.2% [25.3, 45.1] | 0.0% [0.0, 0.0] (88 items) | 0.0% [0.0, 0.0] (78 items) | 58.0% [47.3, 69.0] | 9.1% [3.5, 15.3] |
| present, all | 131 items, 68 photos | 28.2% [20.7, 35.9] | 0.6% [0.0, 1.7] (131 items) | 0.9% [0.0, 3.0] (110 items) | 49.6% [40.9, 58.5] | 10.7% [5.1, 17.2] |
| matched items that say yes | 170 items, 75 photos | 27.1% [19.8, 34.1] | 0.6% [0.0, 1.7] (131 items) | 0.9% [0.0, 3.0] (110 items) | 50.6% [44.0, 57.3] | 8.8% [4.5, 13.8] |

### E1, under `none`: D by `box_area` tercile

| Set | Tercile | Count | `box_area` | D | `loss_evidence` | `loss_ctrl` |
|---|---|---|---|---|---|---|
| present, primary | small | 30 items, 26 photos | 0.001 to 0.055 | +4.96 [+3.01, +7.41] | +4.98 [+3.03, +7.43] | +0.02 [-0.05, +0.09] |
| present, primary | medium | 30 items, 25 photos | 0.057 to 0.180 | +8.23 [+5.86, +10.97] | +8.15 [+5.92, +10.72] | -0.08 [-0.38, +0.24] |
| present, primary | large | 28 items, 22 photos | 0.185 to 0.418 | +8.95 [+5.71, +12.79] | +8.55 [+5.61, +11.96] | -0.41 [-0.98, +0.08] |
| present, all | small | 44 items, 32 photos | 0.001 to 0.051 | +3.81 [+2.41, +5.52] | +3.85 [+2.45, +5.56] | +0.04 [-0.02, +0.09] |
| present, all | medium | 43 items, 31 photos | 0.052 to 0.168 | +6.74 [+5.00, +8.60] | +6.52 [+4.82, +8.36] | -0.22 [-0.35, -0.10] |
| present, all | large | 44 items, 33 photos | 0.168 to 0.418 | +7.62 [+5.12, +10.45] | +7.33 [+5.09, +9.85] | -0.29 [-0.74, +0.13] |

### E1, under `none`: items with another X outside the boxes (`d1` = yes) against the rest

| Set | Group | Count | D | `loss_evidence` | `ld_clean` |
|---|---|---|---|---|---|
| present, all | `d1` = yes | 43 items, 33 photos | +3.41 [+1.99, +5.01] | +3.24 [+1.86, +4.79] | +10.90 [+8.57, +13.23] |
| present, all | the rest | 88 items, 55 photos | +7.34 [+5.73, +9.13] | +7.19 [+5.71, +8.84] | +11.67 [+10.17, +13.22] |
| present, all | `d1` = no | 12 items, 11 photos | +5.36 [+2.74, +8.64] | +5.17 [+2.57, +8.44] | +10.05 [+6.39, +14.38] |
| present, all | `d1` = unclear | 6 items, 5 photos | +7.60 [+0.82, +17.97] | +7.42 [+0.85, +17.16] | +8.04 [+2.49, +15.59] |
| present, all | unchecked | 70 items, 47 photos | +7.66 [+5.75, +9.66] | +7.52 [+5.78, +9.34] | +12.25 [+10.56, +13.98] |
| present, all | `d1` = yes minus the rest, D |  | -3.94 [-6.33, -1.63] |  |  |
| items with a valid control set | `d1` = yes | 47 items, 36 photos | +3.24 [+2.00, +4.54] | +3.09 [+1.89, +4.36] | +9.74 [+7.47, +12.00] |
| items with a valid control set | the rest | 115 items, 62 photos | +6.15 [+4.86, +7.53] | +6.05 [+4.85, +7.34] | +7.61 [+5.71, +9.58] |
| items with a valid control set | `d1` = no | 12 items, 11 photos | +5.36 [+2.74, +8.64] | +5.17 [+2.57, +8.44] | +10.05 [+6.39, +14.38] |
| items with a valid control set | `d1` = unclear | 9 items, 8 photos | +5.06 [+0.36, +11.80] | +4.90 [+0.33, +11.35] | +4.42 [-0.51, +10.33] |
| items with a valid control set | unchecked | 94 items, 56 photos | +6.36 [+4.96, +7.93] | +6.28 [+4.97, +7.72] | +7.60 [+5.43, +9.79] |
| items with a valid control set | `d1` = yes minus the rest, D |  | -2.91 [-4.73, -1.04] |  |  |
| all matched items | `d1` = yes | 55 items, 40 photos | n/a | +3.09 [+2.08, +4.22] | +9.75 [+7.93, +11.70] |
| all matched items | the rest | 153 items, 70 photos | n/a | +6.32 [+5.31, +7.36] | +8.45 [+6.74, +10.19] |
| all matched items | `d1` = no | 14 items, 12 photos | n/a | +5.06 [+2.76, +7.99] | +10.80 [+7.19, +14.48] |
| all matched items | `d1` = unclear | 9 items, 8 photos | n/a | +4.90 [+0.33, +11.35] | +4.42 [-0.51, +10.33] |
| all matched items | unchecked | 130 items, 69 photos | n/a | +6.56 [+5.48, +7.64] | +8.47 [+6.61, +10.32] |
| all matched items | `d1` = yes minus the rest, loss_evidence |  |  | -3.23 [-4.72, -1.71] |  |

### E1, version 3 row: within the items DJ checked, under `none`

| Group | Count | `loss_evidence` | `ld_clean` | `drop_h` | DJ's drop |
|---|---|---|---|---|---|
| `d1` = yes | 55 items, 40 photos | +3.09 [+2.08, +4.22] | +9.75 [+7.93, +11.70] | +3.89 [+2.90, +4.90] | +3.87 [+2.88, +4.87] |
| `d1` = no | 14 items, 12 photos | +5.06 [+2.76, +7.99] | +10.80 [+7.19, +14.48] | +13.67 [+7.89, +19.42] | +13.85 [+8.11, +19.55] |
| `d1` = unclear | 9 items, 8 photos | +4.90 [+0.33, +11.35] | +4.42 [-0.51, +10.33] | +3.43 [+0.40, +9.17] | +3.52 [+0.50, +9.21] |
| yes over no, ratio of means |  | 0.61 [0.32, 1.20] |  |  |  |
| yes minus no |  | -1.96 [-5.39, +0.58] |  |  |  |

### E2, present, primary: per caption, with the paired change from `none`

| Set | Measure | Caption | Count | Mean | Change from `none` | Ratio of means to `none` |
|---|---|---|---|---|---|---|
| present, primary | D | no caption | 88 items, 55 photos | +7.34 [+5.73, +9.13] | n/a |  |
| present, primary | D | visual | 88 items, 55 photos | +6.52 [+5.00, +8.18] | -0.83 [-1.40, -0.30] | 88.7% [81.5, 95.7] |
| present, primary | D | inferable | 88 items, 55 photos | +6.34 [+4.90, +7.93] | -1.01 [-1.57, -0.51] | 86.3% [80.0, 92.6] |
| present, primary | D | unrelated | 88 items, 55 photos | +6.56 [+5.19, +8.06] | -0.78 [-1.31, -0.29] | 89.4% [83.9, 95.7] |
| present, primary | D | non-visual | 88 items, 55 photos | +6.43 [+5.00, +8.02] | -0.91 [-1.40, -0.45] | 87.6% [81.8, 93.5] |
| present, primary | D | answer-stating | 88 items, 55 photos | +6.33 [+4.67, +8.13] | -1.01 [-1.74, -0.29] | 86.2% [76.0, 96.0] |
| present, primary | D | asserted 'There is X.' | 88 items, 55 photos | +6.69 [+5.07, +8.43] | -0.66 [-1.14, -0.17] | 91.1% [84.5, 97.6] |
| present, primary | DJ's net drop | no caption | 88 items, 55 photos | +18.91 [+16.61, +21.21] | n/a |  |
| present, primary | DJ's net drop | visual | 88 items, 55 photos | +16.37 [+14.25, +18.49] | -2.54 [-3.46, -1.59] | 86.6% [82.1, 91.3] |
| present, primary | DJ's net drop | inferable | 88 items, 55 photos | +16.65 [+14.57, +18.76] | -2.26 [-3.18, -1.38] | 88.0% [83.5, 92.4] |
| present, primary | DJ's net drop | unrelated | 88 items, 55 photos | +15.05 [+13.07, +17.07] | -3.86 [-4.88, -2.87] | 79.6% [74.9, 84.3] |
| present, primary | DJ's net drop | non-visual | 88 items, 55 photos | +16.48 [+14.47, +18.44] | -2.43 [-3.50, -1.43] | 87.2% [82.3, 92.0] |
| present, primary | DJ's net drop | answer-stating | 88 items, 55 photos | +17.22 [+15.11, +19.19] | -1.69 [-2.84, -0.58] | 91.0% [85.5, 96.8] |
| present, primary | DJ's net drop | asserted 'There is X.' | 88 items, 55 photos | +17.48 [+15.35, +19.54] | -1.44 [-2.20, -0.66] | 92.4% [88.7, 96.3] |
| present, primary | `loss_evidence` | no caption | 88 items, 55 photos | +7.19 [+5.71, +8.84] | n/a |  |
| present, primary | `loss_evidence` | visual | 88 items, 55 photos | +6.53 [+5.11, +8.10] | -0.67 [-1.22, -0.15] | 90.8% [83.6, 97.8] |
| present, primary | `loss_evidence` | inferable | 88 items, 55 photos | +6.26 [+4.93, +7.73] | -0.93 [-1.47, -0.46] | 87.1% [80.9, 93.3] |
| present, primary | `loss_evidence` | unrelated | 88 items, 55 photos | +6.46 [+5.21, +7.82] | -0.73 [-1.25, -0.24] | 89.8% [84.3, 96.3] |
| present, primary | `loss_evidence` | non-visual | 88 items, 55 photos | +6.29 [+4.94, +7.76] | -0.90 [-1.41, -0.41] | 87.5% [81.2, 93.8] |
| present, primary | `loss_evidence` | answer-stating | 88 items, 55 photos | +6.17 [+4.59, +7.87] | -1.02 [-1.74, -0.31] | 85.8% [75.3, 95.8] |
| present, primary | `loss_evidence` | asserted 'There is X.' | 88 items, 55 photos | +6.46 [+4.94, +8.10] | -0.74 [-1.20, -0.26] | 89.8% [83.1, 96.4] |
| present, primary | `loss_ctrl` | no caption | 88 items, 55 photos | -0.15 [-0.37, +0.05] | n/a |  |
| present, primary | `loss_ctrl` | visual | 88 items, 55 photos | +0.01 [-0.19, +0.22] | +0.16 [+0.02, +0.30] | -8.1% [-836.5, 710.4] |
| present, primary | `loss_ctrl` | inferable | 88 items, 55 photos | -0.07 [-0.28, +0.15] | +0.08 [-0.04, +0.20] | 48.7% [-412.0, 443.6] |
| present, primary | `loss_ctrl` | unrelated | 88 items, 55 photos | -0.10 [-0.34, +0.11] | +0.05 [-0.04, +0.15] | 67.5% [-246.7, 328.8] |
| present, primary | `loss_ctrl` | non-visual | 88 items, 55 photos | -0.14 [-0.38, +0.12] | +0.01 [-0.16, +0.17] | 94.9% [-322.5, 563.7] |
| present, primary | `loss_ctrl` | answer-stating | 88 items, 55 photos | -0.16 [-0.33, -0.01] | -0.01 [-0.15, +0.12] | 106.9% [-347.0, 618.3] |
| present, primary | `loss_ctrl` | asserted 'There is X.' | 88 items, 55 photos | -0.23 [-0.45, -0.05] | -0.08 [-0.20, +0.04] | 152.1% [-530.0, 897.6] |

### E2, present, all: per caption, with the paired change from `none`

| Set | Measure | Caption | Count | Mean | Change from `none` | Ratio of means to `none` |
|---|---|---|---|---|---|---|
| present, all | D | no caption | 131 items, 68 photos | +6.05 [+4.85, +7.38] | n/a |  |
| present, all | D | visual | 131 items, 68 photos | +5.48 [+4.35, +6.71] | -0.57 [-0.95, -0.22] | 90.5% [84.7, 96.2] |
| present, all | D | inferable | 131 items, 68 photos | +5.19 [+4.14, +6.34] | -0.86 [-1.27, -0.48] | 85.8% [80.2, 91.5] |
| present, all | D | unrelated | 131 items, 68 photos | +5.47 [+4.44, +6.61] | -0.58 [-0.97, -0.21] | 90.4% [85.4, 96.1] |
| present, all | D | non-visual | 131 items, 68 photos | +5.40 [+4.32, +6.58] | -0.66 [-1.02, -0.31] | 89.2% [83.9, 94.6] |
| present, all | D | answer-stating | 131 items, 68 photos | +5.29 [+4.08, +6.58] | -0.76 [-1.32, -0.21] | 87.4% [78.0, 96.4] |
| present, all | D | asserted 'There is X.' | 131 items, 68 photos | +5.47 [+4.29, +6.76] | -0.58 [-0.94, -0.22] | 90.4% [84.6, 96.2] |
| present, all | DJ's net drop | no caption | 131 items, 68 photos | +13.88 [+11.70, +16.09] | n/a |  |
| present, all | DJ's net drop | visual | 131 items, 68 photos | +12.16 [+10.21, +14.09] | -1.73 [-2.44, -1.03] | 87.6% [83.2, 92.2] |
| present, all | DJ's net drop | inferable | 131 items, 68 photos | +12.24 [+10.35, +14.16] | -1.64 [-2.37, -0.96] | 88.2% [83.9, 92.6] |
| present, all | DJ's net drop | unrelated | 131 items, 68 photos | +11.23 [+9.45, +13.03] | -2.66 [-3.48, -1.88] | 80.9% [76.5, 85.4] |
| present, all | DJ's net drop | non-visual | 131 items, 68 photos | +12.31 [+10.49, +14.15] | -1.57 [-2.37, -0.84] | 88.7% [84.0, 93.4] |
| present, all | DJ's net drop | answer-stating | 131 items, 68 photos | +13.13 [+11.09, +15.12] | -0.75 [-1.71, +0.16] | 94.6% [88.3, 101.2] |
| present, all | DJ's net drop | asserted 'There is X.' | 131 items, 68 photos | +12.88 [+10.90, +14.90] | -1.00 [-1.57, -0.47] | 92.8% [89.3, 96.5] |
| present, all | `loss_evidence` | no caption | 131 items, 68 photos | +5.90 [+4.76, +7.14] | n/a |  |
| present, all | `loss_evidence` | visual | 131 items, 68 photos | +5.47 [+4.39, +6.64] | -0.43 [-0.80, -0.07] | 92.8% [86.7, 98.7] |
| present, all | `loss_evidence` | inferable | 131 items, 68 photos | +5.13 [+4.12, +6.22] | -0.77 [-1.17, -0.39] | 87.0% [81.5, 93.1] |
| present, all | `loss_evidence` | unrelated | 131 items, 68 photos | +5.37 [+4.39, +6.43] | -0.53 [-0.92, -0.16] | 91.1% [85.8, 97.0] |
| present, all | `loss_evidence` | non-visual | 131 items, 68 photos | +5.28 [+4.25, +6.40] | -0.62 [-0.99, -0.27] | 89.5% [84.1, 95.2] |
| present, all | `loss_evidence` | answer-stating | 131 items, 68 photos | +5.13 [+3.98, +6.36] | -0.76 [-1.33, -0.21] | 87.1% [77.4, 96.4] |
| present, all | `loss_evidence` | asserted 'There is X.' | 131 items, 68 photos | +5.29 [+4.18, +6.50] | -0.61 [-0.96, -0.26] | 89.7% [83.9, 95.5] |
| present, all | `loss_ctrl` | no caption | 131 items, 68 photos | -0.16 [-0.31, -0.01] | n/a |  |
| present, all | `loss_ctrl` | visual | 131 items, 68 photos | -0.01 [-0.16, +0.14] | +0.15 [+0.04, +0.26] | 5.2% [-347.5, 85.5] |
| present, all | `loss_ctrl` | inferable | 131 items, 68 photos | -0.06 [-0.21, +0.09] | +0.09 [-0.01, +0.21] | 39.4% [-191.6, 135.0] |
| present, all | `loss_ctrl` | unrelated | 131 items, 68 photos | -0.10 [-0.27, +0.05] | +0.05 [-0.03, +0.14] | 65.0% [-83.0, 143.0] |
| present, all | `loss_ctrl` | non-visual | 131 items, 68 photos | -0.12 [-0.29, +0.06] | +0.04 [-0.10, +0.17] | 76.0% [-106.6, 255.0] |
| present, all | `loss_ctrl` | answer-stating | 131 items, 68 photos | -0.16 [-0.28, -0.04] | +0.00 [-0.10, +0.11] | 99.9% [27.3, 335.4] |
| present, all | `loss_ctrl` | asserted 'There is X.' | 131 items, 68 photos | -0.18 [-0.33, -0.06] | -0.03 [-0.12, +0.07] | 117.7% [45.6, 377.5] |

### E2, items with a valid control set: per caption, with the paired change from `none`

| Set | Measure | Caption | Count | Mean | Change from `none` | Ratio of means to `none` |
|---|---|---|---|---|---|---|
| items with a valid control set | D | no caption | 162 items, 74 photos | +5.30 [+4.34, +6.38] | n/a |  |
| items with a valid control set | D | visual | 162 items, 74 photos | +4.73 [+3.79, +5.76] | -0.57 [-0.89, -0.26] | 89.2% [83.1, 94.9] |
| items with a valid control set | D | inferable | 162 items, 74 photos | +4.57 [+3.69, +5.54] | -0.73 [-1.06, -0.44] | 86.2% [80.9, 91.3] |
| items with a valid control set | D | unrelated | 162 items, 74 photos | +4.72 [+3.87, +5.64] | -0.59 [-0.95, -0.25] | 88.9% [83.3, 94.9] |
| items with a valid control set | D | non-visual | 162 items, 74 photos | +4.68 [+3.80, +5.62] | -0.63 [-0.94, -0.33] | 88.2% [83.0, 93.4] |
| items with a valid control set | D | answer-stating | 162 items, 74 photos | +4.63 [+3.64, +5.72] | -0.68 [-1.23, -0.15] | 87.2% [77.2, 97.1] |
| items with a valid control set | D | asserted 'There is X.' | 162 items, 74 photos | +4.85 [+3.90, +5.88] | -0.46 [-0.78, -0.14] | 91.4% [85.5, 97.2] |
| items with a valid control set | DJ's net drop | no caption | 162 items, 74 photos | +11.80 [+9.85, +13.81] | n/a |  |
| items with a valid control set | DJ's net drop | visual | 162 items, 74 photos | +10.35 [+8.61, +12.16] | -1.44 [-2.05, -0.83] | 87.8% [83.4, 92.6] |
| items with a valid control set | DJ's net drop | inferable | 162 items, 74 photos | +10.47 [+8.81, +12.20] | -1.33 [-1.96, -0.75] | 88.8% [84.5, 93.1] |
| items with a valid control set | DJ's net drop | unrelated | 162 items, 74 photos | +9.58 [+8.02, +11.20] | -2.22 [-2.96, -1.53] | 81.2% [76.8, 85.9] |
| items with a valid control set | DJ's net drop | non-visual | 162 items, 74 photos | +10.52 [+8.91, +12.19] | -1.28 [-1.96, -0.65] | 89.2% [84.6, 94.0] |
| items with a valid control set | DJ's net drop | answer-stating | 162 items, 74 photos | +11.33 [+9.53, +13.18] | -0.47 [-1.30, +0.31] | 96.0% [89.5, 102.9] |
| items with a valid control set | DJ's net drop | asserted 'There is X.' | 162 items, 74 photos | +11.06 [+9.31, +12.82] | -0.74 [-1.26, -0.26] | 93.7% [90.0, 97.7] |
| items with a valid control set | `loss_evidence` | no caption | 162 items, 74 photos | +5.19 [+4.26, +6.20] | n/a |  |
| items with a valid control set | `loss_evidence` | visual | 162 items, 74 photos | +4.73 [+3.80, +5.71] | -0.47 [-0.79, -0.15] | 91.0% [84.6, 97.2] |
| items with a valid control set | `loss_evidence` | inferable | 162 items, 74 photos | +4.52 [+3.67, +5.45] | -0.67 [-0.99, -0.38] | 87.1% [81.6, 92.6] |
| items with a valid control set | `loss_evidence` | unrelated | 162 items, 74 photos | +4.65 [+3.83, +5.51] | -0.55 [-0.90, -0.21] | 89.5% [83.7, 95.7] |
| items with a valid control set | `loss_evidence` | non-visual | 162 items, 74 photos | +4.61 [+3.76, +5.49] | -0.58 [-0.88, -0.28] | 88.8% [83.5, 94.2] |
| items with a valid control set | `loss_evidence` | answer-stating | 162 items, 74 photos | +4.53 [+3.59, +5.56] | -0.67 [-1.20, -0.14] | 87.2% [77.2, 97.2] |
| items with a valid control set | `loss_evidence` | asserted 'There is X.' | 162 items, 74 photos | +4.71 [+3.80, +5.69] | -0.49 [-0.80, -0.18] | 90.7% [84.9, 96.6] |
| items with a valid control set | `loss_ctrl` | no caption | 162 items, 74 photos | -0.11 [-0.26, +0.03] | n/a |  |
| items with a valid control set | `loss_ctrl` | visual | 162 items, 74 photos | -0.01 [-0.14, +0.12] | +0.10 [+0.00, +0.21] | 5.5% [-472.5, 367.2] |
| items with a valid control set | `loss_ctrl` | inferable | 162 items, 74 photos | -0.05 [-0.18, +0.09] | +0.06 [-0.03, +0.16] | 44.5% [-266.7, 296.0] |
| items with a valid control set | `loss_ctrl` | unrelated | 162 items, 74 photos | -0.07 [-0.21, +0.06] | +0.04 [-0.03, +0.11] | 63.6% [-151.0, 231.2] |
| items with a valid control set | `loss_ctrl` | non-visual | 162 items, 74 photos | -0.06 [-0.21, +0.09] | +0.05 [-0.06, +0.16] | 57.5% [-282.4, 349.5] |
| items with a valid control set | `loss_ctrl` | answer-stating | 162 items, 74 photos | -0.10 [-0.22, +0.02] | +0.01 [-0.08, +0.10] | 89.7% [-115.3, 333.6] |
| items with a valid control set | `loss_ctrl` | asserted 'There is X.' | 162 items, 74 photos | -0.14 [-0.28, -0.00] | -0.03 [-0.11, +0.05] | 124.5% [-138.1, 476.3] |

### E2, all 208 matched items: raw losses per caption, with the paired change from `none`

| Set | Measure | Caption | Count | Mean | Change from `none` | Ratio of means to `none` |
|---|---|---|---|---|---|---|
| all matched items | `loss_evidence` | no caption | 208 items, 78 photos | +5.47 [+4.64, +6.34] | n/a |  |
| all matched items | `loss_evidence` | visual | 208 items, 78 photos | +5.01 [+4.17, +5.88] | -0.46 [-0.78, -0.15] | 91.6% [85.8, 97.2] |
| all matched items | `loss_evidence` | inferable | 208 items, 78 photos | +4.67 [+3.89, +5.47] | -0.80 [-1.08, -0.53] | 85.4% [80.5, 90.0] |
| all matched items | `loss_evidence` | unrelated | 208 items, 78 photos | +5.26 [+4.43, +6.13] | -0.21 [-0.62, +0.24] | 96.2% [89.2, 104.5] |
| all matched items | `loss_evidence` | non-visual | 208 items, 78 photos | +5.01 [+4.16, +5.87] | -0.46 [-0.77, -0.15] | 91.6% [85.8, 97.3] |
| all matched items | `loss_evidence` | answer-stating | 208 items, 78 photos | +4.05 [+3.24, +4.87] | -1.42 [-1.96, -0.91] | 74.0% [65.1, 82.9] |
| all matched items | `loss_evidence` | asserted 'There is X.' | 208 items, 78 photos | +4.54 [+3.77, +5.33] | -0.93 [-1.26, -0.62] | 83.0% [77.6, 88.3] |
| all matched items | DJ's drop | no caption | 208 items, 78 photos | +13.85 [+12.05, +15.69] | n/a |  |
| all matched items | DJ's drop | visual | 208 items, 78 photos | +11.68 [+10.06, +13.39] | -2.17 [-2.73, -1.61] | 84.4% [80.6, 88.0] |
| all matched items | DJ's drop | inferable | 208 items, 78 photos | +11.92 [+10.40, +13.49] | -1.93 [-2.49, -1.40] | 86.0% [82.9, 89.2] |
| all matched items | DJ's drop | unrelated | 208 items, 78 photos | +11.22 [+9.78, +12.69] | -2.62 [-3.30, -1.97] | 81.1% [77.5, 84.7] |
| all matched items | DJ's drop | non-visual | 208 items, 78 photos | +11.86 [+10.38, +13.43] | -1.99 [-2.59, -1.42] | 85.6% [82.3, 89.0] |
| all matched items | DJ's drop | answer-stating | 208 items, 78 photos | +12.57 [+11.01, +14.16] | -1.28 [-2.03, -0.54] | 90.8% [86.0, 95.8] |
| all matched items | DJ's drop | asserted 'There is X.' | 208 items, 78 photos | +12.54 [+10.95, +14.16] | -1.31 [-1.77, -0.87] | 90.5% [87.9, 93.3] |
| all matched items | `loss_all` | no caption | 208 items, 78 photos | +9.30 [+7.96, +10.71] | n/a |  |
| all matched items | `loss_all` | visual | 208 items, 78 photos | +11.79 [+10.18, +13.58] | +2.49 [+1.54, +3.44] | 126.7% [116.4, 137.9] |
| all matched items | `loss_all` | inferable | 208 items, 78 photos | +11.13 [+9.78, +12.52] | +1.83 [+0.70, +2.91] | 119.7% [107.2, 134.4] |
| all matched items | `loss_all` | unrelated | 208 items, 78 photos | +14.29 [+12.86, +15.82] | +4.99 [+4.10, +5.88] | 153.6% [141.3, 168.9] |
| all matched items | `loss_all` | non-visual | 208 items, 78 photos | +10.95 [+9.58, +12.39] | +1.65 [+0.81, +2.46] | 117.7% [108.3, 128.3] |
| all matched items | `loss_all` | answer-stating | 208 items, 78 photos | +1.89 [+0.74, +3.11] | -7.41 [-8.21, -6.62] | 20.3% [9.0, 29.9] |
| all matched items | `loss_all` | asserted 'There is X.' | 208 items, 78 photos | +2.69 [+1.54, +3.88] | -6.61 [-7.17, -6.06] | 28.9% [19.1, 36.8] |
| all matched items | `drop_h` | no caption | 208 items, 78 photos | +13.87 [+12.07, +15.72] | n/a |  |
| all matched items | `drop_h` | visual | 208 items, 78 photos | +11.71 [+10.08, +13.44] | -2.16 [-2.72, -1.60] | 84.4% [80.7, 88.1] |
| all matched items | `drop_h` | inferable | 208 items, 78 photos | +11.97 [+10.44, +13.56] | -1.90 [-2.45, -1.37] | 86.3% [83.2, 89.4] |
| all matched items | `drop_h` | unrelated | 208 items, 78 photos | +11.25 [+9.78, +12.73] | -2.62 [-3.28, -2.00] | 81.1% [77.7, 84.6] |
| all matched items | `drop_h` | non-visual | 208 items, 78 photos | +11.92 [+10.41, +13.50] | -1.96 [-2.56, -1.39] | 85.9% [82.4, 89.4] |
| all matched items | `drop_h` | answer-stating | 208 items, 78 photos | +12.64 [+11.07, +14.23] | -1.23 [-1.99, -0.50] | 91.1% [86.2, 96.2] |
| all matched items | `drop_h` | asserted 'There is X.' | 208 items, 78 photos | +12.58 [+10.97, +14.21] | -1.30 [-1.75, -0.86] | 90.7% [88.0, 93.4] |

### E2, version 4 row: blocking the box against blocking the whole image

| Set | Caption | Count | `loss_evidence` | `loss_all` | `loss_evidence - loss_all` | Share with `loss_evidence > loss_all` |
|---|---|---|---|---|---|---|
| all matched items | no caption | 208 items, 78 photos | +5.47 [+4.64, +6.34] | +9.30 [+7.96, +10.71] | -3.83 [-5.09, -2.62] | 32.2% [25.6, 38.9] |
| all matched items | visual | 208 items, 78 photos | +5.01 [+4.17, +5.88] | +11.79 [+10.18, +13.58] | -6.78 [-8.41, -5.31] | 22.1% [16.4, 28.0] |
| all matched items | inferable | 208 items, 78 photos | +4.67 [+3.89, +5.47] | +11.13 [+9.78, +12.52] | -6.47 [-7.64, -5.35] | 20.2% [14.6, 26.1] |
| all matched items | unrelated | 208 items, 78 photos | +5.26 [+4.43, +6.13] | +14.29 [+12.86, +15.82] | -9.03 [-10.39, -7.80] | 15.4% [11.4, 19.4] |
| all matched items | non-visual | 208 items, 78 photos | +5.01 [+4.16, +5.87] | +10.95 [+9.58, +12.39] | -5.94 [-7.17, -4.76] | 26.4% [20.6, 32.2] |
| all matched items | answer-stating | 208 items, 78 photos | +4.05 [+3.24, +4.87] | +1.89 [+0.74, +3.11] | +2.16 [+0.84, +3.43] | 59.1% [52.4, 65.7] |
| all matched items | asserted 'There is X.' | 208 items, 78 photos | +4.54 [+3.77, +5.33] | +2.69 [+1.54, +3.88] | +1.85 [+0.63, +3.05] | 53.4% [46.3, 60.1] |
| present, primary | no caption | 88 items, 55 photos | +7.19 [+5.71, +8.84] | +12.16 [+10.67, +13.73] | -4.97 [-6.85, -3.21] | 28.4% [18.6, 38.5] |
| present, primary | visual | 88 items, 55 photos | +6.53 [+5.11, +8.10] | +14.76 [+12.66, +17.15] | -8.23 [-10.63, -6.06] | 17.0% [9.4, 25.8] |
| present, primary | inferable | 88 items, 55 photos | +6.26 [+4.93, +7.73] | +13.57 [+11.66, +15.67] | -7.30 [-9.09, -5.62] | 15.9% [7.5, 25.0] |
| present, primary | unrelated | 88 items, 55 photos | +6.46 [+5.21, +7.82] | +16.35 [+14.42, +18.37] | -9.89 [-11.84, -8.00] | 11.4% [4.8, 18.8] |
| present, primary | non-visual | 88 items, 55 photos | +6.29 [+4.94, +7.76] | +13.61 [+11.93, +15.43] | -7.32 [-9.16, -5.54] | 21.6% [13.6, 29.9] |
| present, primary | answer-stating | 88 items, 55 photos | +6.17 [+4.59, +7.87] | +4.63 [+3.02, +6.37] | +1.54 [-0.87, +3.88] | 60.2% [48.9, 71.1] |
| present, primary | asserted 'There is X.' | 88 items, 55 photos | +6.46 [+4.94, +8.10] | +4.79 [+3.52, +6.13] | +1.67 [-0.31, +3.60] | 58.0% [47.3, 68.5] |
| present, all | no caption | 131 items, 68 photos | +5.90 [+4.76, +7.14] | +11.58 [+10.37, +12.88] | -5.68 [-7.09, -4.36] | 23.7% [16.4, 31.5] |
| present, all | visual | 131 items, 68 photos | +5.47 [+4.39, +6.64] | +14.00 [+12.19, +16.02] | -8.53 [-10.54, -6.68] | 14.5% [8.8, 20.9] |
| present, all | inferable | 131 items, 68 photos | +5.13 [+4.12, +6.22] | +13.10 [+11.56, +14.74] | -7.97 [-9.34, -6.60] | 11.5% [5.6, 18.3] |
| present, all | unrelated | 131 items, 68 photos | +5.37 [+4.39, +6.43] | +15.77 [+14.12, +17.55] | -10.40 [-12.07, -8.83] | 10.7% [5.8, 16.0] |
| present, all | non-visual | 131 items, 68 photos | +5.28 [+4.25, +6.40] | +12.95 [+11.48, +14.48] | -7.67 [-9.18, -6.22] | 17.6% [11.7, 24.0] |
| present, all | answer-stating | 131 items, 68 photos | +5.13 [+3.98, +6.36] | +3.29 [+1.90, +4.77] | +1.84 [+0.10, +3.55] | 61.8% [52.7, 70.5] |
| present, all | asserted 'There is X.' | 131 items, 68 photos | +5.29 [+4.18, +6.50] | +4.25 [+3.11, +5.43] | +1.04 [-0.46, +2.55] | 52.7% [44.1, 60.9] |
| items with a valid control set | no caption | 162 items, 74 photos | +5.19 [+4.26, +6.20] | +8.73 [+7.30, +10.24] | -3.54 [-4.97, -2.14] | 34.0% [26.4, 41.9] |
| items with a valid control set | visual | 162 items, 74 photos | +4.73 [+3.80, +5.71] | +11.62 [+9.85, +13.61] | -6.89 [-8.76, -5.23] | 22.2% [16.0, 29.0] |
| items with a valid control set | inferable | 162 items, 74 photos | +4.52 [+3.67, +5.45] | +11.09 [+9.64, +12.60] | -6.57 [-7.78, -5.37] | 17.3% [11.0, 24.5] |
| items with a valid control set | unrelated | 162 items, 74 photos | +4.65 [+3.83, +5.51] | +13.52 [+11.96, +15.15] | -8.87 [-10.38, -7.47] | 14.2% [9.7, 18.8] |
| items with a valid control set | non-visual | 162 items, 74 photos | +4.61 [+3.76, +5.49] | +10.76 [+9.27, +12.32] | -6.15 [-7.58, -4.78] | 23.5% [17.0, 30.3] |
| items with a valid control set | answer-stating | 162 items, 74 photos | +4.53 [+3.59, +5.56] | +1.24 [-0.15, +2.70] | +3.29 [+1.66, +4.90] | 66.0% [58.1, 73.7] |
| items with a valid control set | asserted 'There is X.' | 162 items, 74 photos | +4.71 [+3.80, +5.69] | +1.97 [+0.73, +3.25] | +2.74 [+1.33, +4.14] | 59.9% [52.2, 67.6] |

### E2: Spearman between `text_pred` and the loss, over all item-captions and within each caption

| Set | Loss | Rows | All item-captions | no caption | visual | inferable | unrelated | non-visual | answer-stating | asserted 'There is X.' |
|---|---|---|---|---|---|---|---|---|---|---|
| present, primary | D | 616 item-captions | -0.083 [-0.162, -0.006] | +0.07 | -0.18 | -0.38 | -0.10 | -0.25 | +0.20 | +0.29 |
| present, all | D | 917 item-captions | -0.090 [-0.155, -0.031] | -0.03 | -0.14 | -0.31 | -0.11 | -0.26 | +0.14 | +0.23 |
| items with a valid control set | D | 1134 item-captions | -0.060 [-0.119, -0.002] | +0.05 | -0.18 | -0.25 | -0.07 | -0.21 | +0.19 | +0.25 |
| all matched items | loss_evidence | 1456 item-captions | -0.121 [-0.172, -0.070] | +0.03 | -0.19 | -0.23 | -0.12 | -0.24 | +0.16 | +0.22 |

### E2: change in D from `none`, items split at the caption's median `text_pred`

| Set | Caption | Median `text_pred` | Upper half | Lower half | Upper minus lower |
|---|---|---|---|---|---|
| present, primary | visual | -6.93 | -1.20 [-2.04, -0.34] | -0.45 [-1.15, +0.22] | -0.75 [-1.89, +0.39] |
| present, primary | inferable | -5.45 | -1.27 [-1.78, -0.75] | -0.75 [-1.70, +0.07] | -0.52 [-1.48, +0.54] |
| present, primary | unrelated | -11.50 | -1.12 [-1.98, -0.29] | -0.45 [-1.12, +0.20] | -0.67 [-1.84, +0.46] |
| present, primary | non-visual | -4.56 | -1.38 [-2.28, -0.61] | -0.44 [-1.05, +0.13] | -0.94 [-2.09, +0.11] |
| present, primary | answer-stating | +12.64 | -1.32 [-2.46, -0.13] | -0.71 [-1.66, +0.20] | -0.61 [-2.11, +0.93] |
| present, primary | asserted 'There is X.' | +11.27 | -0.88 [-1.63, -0.10] | -0.43 [-1.05, +0.14] | -0.45 [-1.46, +0.59] |
| present, all | visual | -6.55 | -0.82 [-1.39, -0.26] | -0.34 [-0.84, +0.16] | -0.48 [-1.28, +0.30] |
| present, all | inferable | -4.13 | -1.11 [-1.56, -0.69] | -0.61 [-1.31, +0.02] | -0.50 [-1.32, +0.33] |
| present, all | unrelated | -11.37 | -0.89 [-1.54, -0.29] | -0.27 [-0.74, +0.16] | -0.62 [-1.42, +0.18] |
| present, all | non-visual | -3.90 | -1.20 [-1.81, -0.61] | -0.12 [-0.59, +0.32] | -1.08 [-1.90, -0.29] |
| present, all | answer-stating | +13.05 | -1.21 [-2.07, -0.29] | -0.32 [-1.05, +0.39] | -0.89 [-2.06, +0.39] |
| present, all | asserted 'There is X.' | +11.97 | -0.75 [-1.35, -0.13] | -0.42 [-0.85, -0.00] | -0.33 [-1.12, +0.49] |

### E2: quintile means of D by `text_pred`, over item-captions

| Set | Quintile | Rows | `text_pred` | Mean `text_pred` | D | `loss_evidence` | Share of rows under `answer` or `asserted` |
|---|---|---|---|---|---|---|---|
| present, primary | 1 | 124 | -19.33 to -9.53 | -13.58 | +7.96 [+6.33, +9.61] | +7.82 [+6.27, +9.40] | 0% |
| present, primary | 2 | 123 | -9.50 to -3.34 | -6.43 | +5.72 [+4.10, +7.67] | +5.72 [+4.22, +7.50] | 0% |
| present, primary | 3 | 123 | -3.33 to +0.54 | -1.21 | +6.65 [+4.94, +8.56] | +6.63 [+5.01, +8.40] | 5% |
| present, primary | 4 | 123 | +0.57 to +9.47 | +4.76 | +5.12 [+3.52, +7.04] | +4.95 [+3.47, +6.70] | 47% |
| present, primary | 5 | 123 | +9.49 to +22.52 | +14.23 | +7.56 [+5.51, +9.72] | +7.28 [+5.31, +9.38] | 91% |
| present, all | 1 | 184 | -19.33 to -9.27 | -13.29 | +6.58 [+5.25, +7.95] | +6.49 [+5.21, +7.81] | 0% |
| present, all | 2 | 183 | -9.25 to -2.76 | -5.88 | +4.94 [+3.72, +6.32] | +4.89 [+3.75, +6.18] | 0% |
| present, all | 3 | 183 | -2.75 to +1.25 | -0.61 | +5.87 [+4.42, +7.52] | +5.83 [+4.44, +7.39] | 4% |
| present, all | 4 | 183 | +1.29 to +10.13 | +5.55 | +4.19 [+3.00, +5.58] | +4.01 [+2.89, +5.28] | 49% |
| present, all | 5 | 184 | +10.38 to +24.01 | +14.59 | +5.81 [+4.38, +7.40] | +5.60 [+4.23, +7.13] | 90% |
| items with a valid control set | 1 | 227 | -19.33 to -9.63 | -13.51 | +5.70 [+4.61, +6.84] | +5.65 [+4.61, +6.77] | 0% |
| items with a valid control set | 2 | 227 | -9.62 to -3.32 | -6.34 | +4.01 [+3.00, +5.15] | +4.00 [+3.04, +5.05] | 0% |
| items with a valid control set | 3 | 226 | -3.31 to +1.01 | -1.09 | +5.04 [+3.82, +6.38] | +5.01 [+3.81, +6.27] | 3% |
| items with a valid control set | 4 | 227 | +1.02 to +9.98 | +5.08 | +3.99 [+2.90, +5.15] | +3.90 [+2.90, +4.93] | 48% |
| items with a valid control set | 5 | 227 | +10.00 to +24.01 | +14.24 | +5.17 [+3.95, +6.57] | +4.97 [+3.80, +6.32] | 91% |

### E3: relay share per caption (`relay` only where `loss_evidence > 0.5`)

| Set | Caption | Items with `loss_evidence > 0.5` | Mean `relay` | Median | 1 - sum of K-direct loss / sum of K-full loss, same items | K-direct(evidence) loss, all items | `loss_evidence`, all items | K-direct(all) loss | `loss_all` |
|---|---|---|---|---|---|---|---|---|---|
| present, primary | no caption | 79 of 88 | 4.4% [0.6, 8.1] | 1.3% | 1.0% [0.1, 1.9] | +7.11 [+5.61, +8.78] | +7.19 [+5.71, +8.84] | +14.64 [+13.07, +16.34] | +12.16 [+10.67, +13.73] |
| present, primary | visual | 77 of 88 | 1.6% [-3.3, 6.6] | 0.3% | 2.5% [0.1, 5.1] | +6.42 [+5.08, +7.91] | +6.53 [+5.11, +8.10] | +16.77 [+14.74, +19.03] | +14.76 [+12.66, +17.15] |
| present, primary | inferable | 80 of 88 | -2.4% [-12.4, 4.2] | 0.5% | 0.5% [-1.1, 2.2] | +6.26 [+4.92, +7.72] | +6.26 [+4.93, +7.73] | +16.14 [+14.25, +18.17] | +13.57 [+11.66, +15.67] |
| present, primary | unrelated | 80 of 88 | 4.7% [1.4, 8.1] | 2.7% | 2.8% [1.1, 4.6] | +6.27 [+5.00, +7.66] | +6.46 [+5.21, +7.82] | +17.02 [+15.31, +18.82] | +16.35 [+14.42, +18.37] |
| present, primary | non-visual | 74 of 88 | 4.5% [-0.5, 10.8] | 0.1% | 1.4% [-0.2, 3.3] | +6.24 [+4.87, +7.73] | +6.29 [+4.94, +7.76] | +15.35 [+13.46, +17.26] | +13.61 [+11.93, +15.43] |
| present, primary | answer-stating | 74 of 88 | 62.3% [54.5, 69.4] | 68.1% | 70.5% [63.9, 75.7] | +1.87 [+1.40, +2.39] | +6.17 [+4.59, +7.87] | +3.80 [+2.75, +5.01] | +4.63 [+3.02, +6.37] |
| present, primary | asserted 'There is X.' | 76 of 88 | 71.1% [66.7, 75.6] | 72.4% | 76.6% [71.0, 81.2] | +1.56 [+1.16, +2.04] | +6.46 [+4.94, +8.10] | +2.35 [+1.93, +2.77] | +4.79 [+3.52, +6.13] |
| present, all | no caption | 109 of 131 | 3.7% [-0.1, 7.4] | 1.4% | 1.1% [0.2, 2.0] | +5.82 [+4.68, +7.07] | +5.90 [+4.76, +7.14] | +13.64 [+12.36, +15.05] | +11.58 [+10.37, +12.88] |
| present, all | visual | 104 of 131 | 2.3% [-1.6, 6.0] | 0.6% | 2.6% [0.6, 4.7] | +5.37 [+4.32, +6.51] | +5.47 [+4.39, +6.64] | +15.90 [+14.10, +17.86] | +14.00 [+12.19, +16.02] |
| present, all | inferable | 107 of 131 | 0.6% [-7.8, 7.2] | 0.6% | 0.9% [-0.5, 2.6] | +5.10 [+4.09, +6.19] | +5.13 [+4.12, +6.22] | +14.98 [+13.43, +16.57] | +13.10 [+11.56, +14.74] |
| present, all | unrelated | 108 of 131 | 4.6% [1.5, 7.9] | 2.0% | 2.5% [1.0, 4.3] | +5.23 [+4.23, +6.32] | +5.37 [+4.39, +6.43] | +16.26 [+14.78, +17.83] | +15.77 [+14.12, +17.55] |
| present, all | non-visual | 101 of 131 | 3.0% [-0.8, 8.0] | 0.2% | 0.9% [-0.6, 2.6] | +5.25 [+4.21, +6.40] | +5.28 [+4.25, +6.40] | +14.32 [+12.74, +15.99] | +12.95 [+11.48, +14.48] |
| present, all | answer-stating | 98 of 131 | 66.0% [58.1, 73.6] | 70.1% | 72.1% [66.7, 76.5] | +1.48 [+1.16, +1.85] | +5.13 [+3.98, +6.36] | +3.25 [+2.47, +4.14] | +3.29 [+1.90, +4.77] |
| present, all | asserted 'There is X.' | 103 of 131 | 72.9% [68.6, 77.2] | 74.9% | 77.2% [72.5, 81.2] | +1.25 [+0.95, +1.60] | +5.29 [+4.18, +6.50] | +2.00 [+1.61, +2.39] | +4.25 [+3.11, +5.43] |
| all matched items | no caption | 171 of 208 | 4.1% [1.5, 6.8] | 1.5% | 1.7% [0.9, 2.7] | +5.37 [+4.55, +6.23] | +5.47 [+4.64, +6.34] | +11.51 [+10.14, +12.95] | +9.30 [+7.96, +10.71] |
| all matched items | visual | 159 of 208 | 0.2% [-2.8, 3.5] | 0.5% | 0.5% [-1.5, 2.6] | +5.06 [+4.23, +5.91] | +5.01 [+4.17, +5.88] | +13.86 [+12.28, +15.56] | +11.79 [+10.18, +13.58] |
| all matched items | inferable | 166 of 208 | 1.2% [-4.7, 6.0] | 1.2% | 1.4% [-0.5, 3.4] | +4.64 [+3.88, +5.43] | +4.67 [+3.89, +5.47] | +12.81 [+11.49, +14.18] | +11.13 [+9.78, +12.52] |
| all matched items | unrelated | 170 of 208 | 4.4% [0.7, 8.0] | 2.8% | 4.5% [2.4, 6.6] | +5.03 [+4.23, +5.86] | +5.26 [+4.43, +6.13] | +14.61 [+13.27, +16.04] | +14.29 [+12.86, +15.82] |
| all matched items | non-visual | 159 of 208 | 0.2% [-3.9, 4.7] | -0.1% | 0.4% [-1.4, 2.2] | +5.02 [+4.17, +5.89] | +5.01 [+4.16, +5.87] | +12.54 [+11.20, +13.97] | +10.95 [+9.58, +12.39] |
| all matched items | answer-stating | 148 of 208 | 59.9% [53.5, 66.2] | 68.0% | 69.4% [64.6, 73.5] | +1.32 [+1.08, +1.59] | +4.05 [+3.24, +4.87] | +2.86 [+2.32, +3.47] | +1.89 [+0.74, +3.11] |
| all matched items | asserted 'There is X.' | 158 of 208 | 68.2% [61.4, 74.6] | 75.1% | 75.6% [71.5, 79.1] | +1.18 [+0.98, +1.41] | +4.54 [+3.77, +5.33] | +2.12 [+1.80, +2.45] | +2.69 [+1.54, +3.88] |

### E3b: caption contribution per caption, present items

| Set | Caption | Count | C | `ld_kc` minus clean `ld` under `none` | Mean absolute value of that | `interaction` | C with the evidence blocked | C with the whole image blocked | `ld_clean` minus clean `ld` under `none` |
|---|---|---|---|---|---|---|---|---|---|
| present, primary | visual | 88 items, 55 photos | -3.28 [-3.87, -2.72] | +0.47 [+0.25, +0.69] | +0.83 | -0.86 [-1.38, -0.37] | -2.43 [-3.03, -1.80] | -5.81 [-7.38, -4.22] | -2.82 [-3.41, -2.26] |
| present, primary | inferable | 88 items, 55 photos | -3.50 [-4.17, -2.86] | +0.49 [+0.22, +0.76] | +0.90 | -1.08 [-1.57, -0.63] | -2.42 [-3.02, -1.84] | -4.83 [-6.73, -2.89] | -3.00 [-3.79, -2.29] |
| present, primary | unrelated | 88 items, 55 photos | -6.62 [-7.49, -5.81] | +0.52 [+0.26, +0.77] | +0.94 | -0.91 [-1.41, -0.43] | -5.71 [-6.62, -4.88] | -10.71 [-11.83, -9.57] | -6.11 [-6.93, -5.34] |
| present, primary | non-visual | 88 items, 55 photos | -2.37 [-3.23, -1.46] | +0.72 [+0.42, +1.04] | +1.14 | -1.17 [-1.71, -0.65] | -1.20 [-2.20, -0.15] | -3.56 [-5.13, -1.95] | -1.64 [-2.54, -0.78] |
| present, primary | answer-stating | 88 items, 55 photos | +4.10 [+3.14, +5.06] | +0.25 [+0.05, +0.45] | +0.69 | -1.11 [-1.85, -0.36] | +5.21 [+4.24, +6.23] | +11.52 [+10.41, +12.63] | +4.35 [+3.45, +5.22] |
| present, primary | asserted 'There is X.' | 88 items, 55 photos | +3.96 [+3.34, +4.60] | +0.20 [+0.00, +0.38] | +0.65 | -0.69 [-1.17, -0.20] | +4.66 [+4.06, +5.27] | +11.20 [+10.60, +11.86] | +4.16 [+3.57, +4.75] |
| present, all | visual | 131 items, 68 photos | -3.16 [-3.63, -2.70] | +0.52 [+0.34, +0.70] | +0.87 | -0.56 [-0.92, -0.23] | -2.60 [-3.09, -2.09] | -5.47 [-6.80, -4.13] | -2.64 [-3.15, -2.14] |
| present, all | inferable | 131 items, 68 photos | -3.36 [-3.89, -2.83] | +0.52 [+0.31, +0.75] | +0.91 | -0.84 [-1.22, -0.48] | -2.52 [-3.04, -1.98] | -4.75 [-6.19, -3.22] | -2.83 [-3.45, -2.22] |
| present, all | unrelated | 131 items, 68 photos | -6.15 [-6.90, -5.43] | +0.56 [+0.35, +0.76] | +0.94 | -0.63 [-1.02, -0.28] | -5.52 [-6.25, -4.83] | -10.20 [-11.26, -9.17] | -5.60 [-6.31, -4.89] |
| present, all | non-visual | 131 items, 68 photos | -2.27 [-2.94, -1.59] | +0.75 [+0.50, +1.02] | +1.18 | -0.78 [-1.19, -0.40] | -1.49 [-2.26, -0.72] | -3.33 [-4.53, -2.10] | -1.51 [-2.19, -0.84] |
| present, all | answer-stating | 131 items, 68 photos | +3.61 [+2.85, +4.32] | +0.32 [+0.16, +0.49] | +0.70 | -0.80 [-1.37, -0.25] | +4.41 [+3.69, +5.10] | +11.84 [+10.94, +12.72] | +3.93 [+3.21, +4.60] |
| present, all | asserted 'There is X.' | 131 items, 68 photos | +3.93 [+3.43, +4.44] | +0.26 [+0.12, +0.41] | +0.63 | -0.55 [-0.90, -0.19] | +4.48 [+4.01, +4.97] | +11.22 [+10.70, +11.75] | +4.20 [+3.73, +4.67] |
| all matched items | visual | 208 items, 78 photos | -2.75 [-3.19, -2.27] | +0.50 [+0.35, +0.64] | +0.86 | -0.60 [-0.91, -0.30] | -2.15 [-2.64, -1.61] | -5.14 [-6.14, -4.16] | -2.25 [-2.71, -1.75] |
| all matched items | inferable | 208 items, 78 photos | -2.75 [-3.26, -2.21] | +0.55 [+0.39, +0.71] | +0.90 | -0.90 [-1.18, -0.63] | -1.86 [-2.42, -1.25] | -4.44 [-5.55, -3.26] | -2.20 [-2.76, -1.63] |
| all matched items | unrelated | 208 items, 78 photos | -5.57 [-6.19, -4.99] | +0.56 [+0.39, +0.72] | +0.92 | -0.32 [-0.72, +0.10] | -5.25 [-5.94, -4.62] | -10.42 [-11.26, -9.58] | -5.02 [-5.61, -4.44] |
| all matched items | non-visual | 208 items, 78 photos | -1.83 [-2.42, -1.20] | +0.75 [+0.56, +0.95] | +1.18 | -0.67 [-0.99, -0.36] | -1.16 [-1.80, -0.49] | -3.17 [-4.11, -2.20] | -1.08 [-1.66, -0.48] |
| all matched items | answer-stating | 208 items, 78 photos | +4.75 [+4.08, +5.42] | +0.31 [+0.18, +0.46] | +0.70 | -1.50 [-2.05, -0.99] | +6.25 [+5.57, +6.94] | +12.10 [+11.48, +12.72] | +5.06 [+4.44, +5.70] |
| all matched items | asserted 'There is X.' | 208 items, 78 photos | +4.45 [+3.94, +4.99] | +0.28 [+0.16, +0.40] | +0.66 | -0.89 [-1.24, -0.58] | +5.34 [+4.83, +5.87] | +11.04 [+10.66, +11.42] | +4.73 [+4.26, +5.23] |

### E3b: cell means (evidence readable or blocked, caption readable or blocked)

| Set | Caption | evidence readable, caption readable (`ld_clean`) | evidence blocked, caption readable (`ld_ko_evidence`) | evidence readable, caption blocked (`ld_kc`) | both blocked (`ld_ko_evidence_kc`) | image blocked, caption readable (`ld_ko_all`) | image and caption blocked (`ld_ko_all_kc`) |
|---|---|---|---|---|---|---|---|
| present, primary | visual | +8.85 [+7.26, +10.52] | +2.32 [+0.50, +4.25] | +12.14 [+10.53, +13.79] | +4.75 [+2.91, +6.69] | -5.91 [-7.52, -4.29] | -0.10 [-0.53, +0.31] |
| present, primary | inferable | +8.66 [+7.13, +10.24] | +2.40 [+0.48, +4.43] | +12.16 [+10.54, +13.83] | +4.81 [+2.96, +6.79] | -4.91 [-6.81, -2.94] | -0.07 [-0.48, +0.33] |
| present, primary | unrelated | +5.56 [+4.15, +7.03] | -0.90 [-2.24, +0.53] | +12.18 [+10.59, +13.84] | +4.81 [+3.04, +6.68] | -10.79 [-11.90, -9.68] | -0.08 [-0.52, +0.35] |
| present, primary | non-visual | +10.02 [+8.50, +11.56] | +3.73 [+1.77, +5.78] | +12.39 [+10.71, +14.11] | +4.93 [+3.03, +6.94] | -3.59 [-5.04, -2.13] | -0.03 [-0.48, +0.42] |
| present, primary | answer-stating | +16.02 [+14.74, +17.30] | +9.85 [+8.09, +11.62] | +11.91 [+10.32, +13.56] | +4.64 [+2.86, +6.52] | +11.39 [+10.12, +12.65] | -0.13 [-0.54, +0.28] |
| present, primary | asserted 'There is X.' | +15.82 [+14.57, +17.12] | +9.37 [+7.61, +11.17] | +11.86 [+10.29, +13.50] | +4.71 [+2.93, +6.59] | +11.04 [+10.26, +11.82] | -0.17 [-0.58, +0.24] |
| present, all | visual | +8.77 [+7.42, +10.23] | +3.30 [+1.79, +4.88] | +11.94 [+10.62, +13.31] | +5.90 [+4.49, +7.37] | -5.23 [-6.61, -3.84] | +0.24 [-0.12, +0.60] |
| present, all | inferable | +8.58 [+7.27, +9.99] | +3.45 [+1.96, +5.04] | +11.94 [+10.61, +13.32] | +5.97 [+4.55, +7.45] | -4.52 [-5.95, -2.97] | +0.24 [-0.11, +0.59] |
| present, all | unrelated | +5.82 [+4.52, +7.17] | +0.45 [-0.81, +1.77] | +11.97 [+10.65, +13.35] | +5.97 [+4.59, +7.42] | -9.95 [-11.08, -8.87] | +0.24 [-0.12, +0.61] |
| present, all | non-visual | +9.90 [+8.64, +11.25] | +4.62 [+3.06, +6.19] | +12.17 [+10.81, +13.60] | +6.11 [+4.66, +7.66] | -3.05 [-4.17, -1.91] | +0.29 [-0.07, +0.66] |
| present, all | answer-stating | +15.34 [+14.23, +16.47] | +10.21 [+8.90, +11.50] | +11.74 [+10.43, +13.11] | +5.80 [+4.42, +7.23] | +12.05 [+11.02, +13.09] | +0.21 [-0.15, +0.57] |
| present, all | asserted 'There is X.' | +15.61 [+14.54, +16.72] | +10.33 [+8.99, +11.66] | +11.68 [+10.39, +13.02] | +5.85 [+4.48, +7.28] | +11.37 [+10.70, +12.04] | +0.15 [-0.20, +0.50] |
| all matched items | visual | +6.54 [+5.13, +8.01] | +1.53 [+0.26, +2.84] | +9.29 [+7.83, +10.77] | +3.68 [+2.37, +5.01] | -5.25 [-6.27, -4.24] | -0.11 [-0.37, +0.14] |
| all matched items | inferable | +6.59 [+5.31, +7.94] | +1.92 [+0.70, +3.23] | +9.34 [+7.90, +10.81] | +3.77 [+2.47, +5.12] | -4.55 [-5.65, -3.35] | -0.10 [-0.36, +0.15] |
| all matched items | unrelated | +3.78 [+2.44, +5.09] | -1.49 [-2.64, -0.32] | +9.35 [+7.90, +10.83] | +3.77 [+2.48, +5.08] | -10.52 [-11.37, -9.65] | -0.10 [-0.36, +0.16] |
| all matched items | non-visual | +7.71 [+6.40, +9.08] | +2.71 [+1.33, +4.11] | +9.54 [+8.05, +11.07] | +3.87 [+2.52, +5.25] | -3.24 [-4.15, -2.28] | -0.07 [-0.34, +0.20] |
| all matched items | answer-stating | +13.86 [+12.80, +14.95] | +9.81 [+8.69, +10.94] | +9.11 [+7.67, +10.56] | +3.56 [+2.27, +4.88] | +11.97 [+11.26, +12.66] | -0.14 [-0.39, +0.11] |
| all matched items | asserted 'There is X.' | +13.52 [+12.42, +14.67] | +8.98 [+7.86, +10.13] | +9.07 [+7.65, +10.52] | +3.64 [+2.37, +4.96] | +10.83 [+10.36, +11.29] | -0.21 [-0.47, +0.04] |

### E3b: absent partners per caption

| Set | Caption | Count | `ld_clean` | Share yes | `ld_ko_all` | Share yes, image blocked | `ld_clean` minus clean `ld` under `none` | C | `ld_kc` minus clean `ld` under `none` | `ld_ko_all` minus `ld_ko_all` under `none` | DJ's `orig` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| absent partners | no caption | 198 items, 77 photos | -13.79 [-14.92, -12.61] | 10.1% | -1.22 [-1.58, -0.87] | 34.3% |  |  |  |  | -13.80 |
| absent partners | visual | 198 items, 77 photos | -14.79 [-15.78, -13.75] | 5.1% | -14.22 [-14.88, -13.52] | 0.5% | -1.00 [-1.38, -0.62] | -0.81 [-1.20, -0.42] | -0.19 [-0.30, -0.07] | -13.00 [-13.75, -12.21] | -14.75 |
| absent partners | inferable | 198 items, 77 photos | -14.00 [-15.02, -12.93] | 6.6% | -11.42 [-12.34, -10.43] | 5.6% | -0.21 [-0.58, +0.19] | -0.15 [-0.51, +0.23] | -0.06 [-0.18, +0.06] | -10.20 [-11.18, -9.16] | -13.96 |
| absent partners | unrelated | 198 items, 77 photos | -14.16 [-15.00, -13.27] | 3.5% | -12.06 [-12.77, -11.30] | 3.0% | -0.37 [-0.85, +0.11] | -0.34 [-0.82, +0.14] | -0.03 [-0.13, +0.06] | -10.84 [-11.56, -10.09] | -14.11 |
| absent partners | non-visual | 198 items, 77 photos | -14.31 [-15.27, -13.28] | 5.6% | -12.28 [-12.96, -11.55] | 0.5% | -0.52 [-1.01, -0.04] | -0.35 [-0.83, +0.10] | -0.17 [-0.34, -0.03] | -11.06 [-11.86, -10.24] | -14.30 |
| absent partners | asserted 'There is X.' | 198 items, 77 photos | -8.63 [-9.77, -7.44] | 16.2% | +10.26 [+9.71, +10.79] | 98.0% | +5.17 [+4.69, +5.63] | +4.99 [+4.56, +5.42] | +0.18 [+0.09, +0.26] | +11.48 [+11.09, +11.87] | -8.58 |
| absent partners, no ambiguous | no caption | 170 items, 75 photos | -16.07 [-16.84, -15.26] | 1.8% | -1.42 [-1.81, -1.05] | 31.2% |  |  |  |  | -16.06 |
| absent partners, no ambiguous | visual | 170 items, 75 photos | -16.90 [-17.54, -16.20] | 1.8% | -15.14 [-15.68, -14.54] | 0.0% | -0.83 [-1.16, -0.50] | -0.63 [-0.98, -0.28] | -0.20 [-0.30, -0.10] | -13.72 [-14.39, -13.00] | -16.86 |
| absent partners, no ambiguous | inferable | 170 items, 75 photos | -15.93 [-16.68, -15.12] | 2.4% | -11.95 [-12.89, -10.90] | 5.9% | +0.14 [-0.23, +0.53] | +0.19 [-0.18, +0.58] | -0.05 [-0.14, +0.04] | -10.53 [-11.54, -9.41] | -15.87 |
| absent partners, no ambiguous | unrelated | 170 items, 75 photos | -15.72 [-16.32, -15.09] | 1.2% | -12.72 [-13.40, -12.00] | 1.8% | +0.35 [-0.07, +0.76] | +0.43 [+0.03, +0.84] | -0.09 [-0.18, +0.01] | -11.30 [-12.02, -10.55] | -15.66 |
| absent partners, no ambiguous | non-visual | 170 items, 75 photos | -16.34 [-17.00, -15.63] | 1.8% | -12.84 [-13.55, -12.07] | 0.6% | -0.27 [-0.69, +0.12] | -0.12 [-0.54, +0.28] | -0.16 [-0.26, -0.06] | -11.41 [-12.21, -10.58] | -16.34 |
| absent partners, no ambiguous | asserted 'There is X.' | 170 items, 75 photos | -10.76 [-11.74, -9.76] | 6.5% | +10.21 [+9.62, +10.79] | 97.6% | +5.31 [+4.85, +5.77] | +5.13 [+4.69, +5.58] | +0.18 [+0.10, +0.25] | +11.64 [+11.25, +12.02] | -10.70 |

### E3b: check on K-cap

| Check | Value |
|---|---|
| pairs of captions of one item with the same number of caption tokens | 176 |
| largest difference in `ld_kc` within such a pair | 0.0000 |
| median difference | 0.0000 |

### Validation against DJ: Spearman over items

| Pair | Rows | Count | Spearman |
|---|---|---|---|
| `loss_evidence` with DJ's drop | matched, `none` | 208 items, 78 photos | +0.522 [+0.394, +0.633] |
| `loss_evidence` with DJ's drop | primary, `none` | 88 items, 55 photos | +0.143 [-0.096, +0.368] |
| D with DJ's net drop | valid control set, `none` | 162 items, 74 photos | +0.523 [+0.344, +0.672] |
| `loss_ctrl1` with DJ's control drop | items with a valid `ctrl1`, `none` | 136 items, 70 photos | +0.187 [-0.013, +0.380] |
| `drop_h` with DJ's drop (same blurred image) | matched, `none` | 208 items, 78 photos | +0.999 [+0.998, +0.999] |
| `support_all` with DJ's drop | matched, `none` | 208 items, 78 photos | +0.675 [+0.590, +0.750] |
| `ld_ko_all` with DJ's text-only score, no caption | matched present | 208 items, 78 photos | +0.747 [+0.671, +0.807] |
| `ld_ko_all` with DJ's text-only score, visual | matched present | 208 items, 78 photos | +0.977 [+0.963, +0.984] |
| `ld_ko_all` with DJ's text-only score, inferable | matched present | 208 items, 78 photos | +0.973 [+0.955, +0.981] |
| `ld_ko_all` with DJ's text-only score, unrelated | matched present | 208 items, 78 photos | +0.974 [+0.963, +0.980] |
| `ld_ko_all` with DJ's text-only score, non-visual | matched present | 208 items, 78 photos | +0.967 [+0.950, +0.977] |
| `ld_ko_all` with DJ's text-only score, answer-stating | matched present | 208 items, 78 photos | +0.854 [+0.806, +0.888] |
| `ld_ko_all` with DJ's text-only score, asserted 'There is X.' | matched present | 208 items, 78 photos | +0.818 [+0.766, +0.859] |
| `ld_ko_all` with DJ's text-only score, no caption | absent partners | 198 items, 77 photos | +0.670 [+0.569, +0.753] |
| `ld_ko_all` with DJ's text-only score, visual | absent partners | 198 items, 77 photos | +0.967 [+0.947, +0.978] |
| `ld_ko_all` with DJ's text-only score, inferable | absent partners | 198 items, 77 photos | +0.967 [+0.950, +0.976] |
| `ld_ko_all` with DJ's text-only score, unrelated | absent partners | 198 items, 77 photos | +0.969 [+0.952, +0.978] |
| `ld_ko_all` with DJ's text-only score, non-visual | absent partners | 198 items, 77 photos | +0.949 [+0.921, +0.967] |
| `ld_ko_all` with DJ's text-only score, asserted 'There is X.' | absent partners | 198 items, 77 photos | +0.849 [+0.803, +0.882] |

### Harness scores against DJ's on the same image, 208 matched present items (eager against `sdpa`, one prompt against batches of 8)

| Caption | Median abs. gap, original image | Largest | Median abs. gap, blurred image | Largest | Mean signed gap, original | Mean signed gap, blurred | Answers that differ, original | Answers that differ, blurred |
|---|---|---|---|---|---|---|---|---|
| no caption | 0.182 | 1.007 | 0.144 | 0.984 | +0.009 | -0.015 | 1 | 0 |
| visual | 0.160 | 0.787 | 0.120 | 0.894 | +0.005 | -0.024 | 3 | 1 |
| inferable | 0.185 | 1.181 | 0.140 | 0.680 | +0.026 | -0.031 | 1 | 0 |
| unrelated | 0.188 | 1.114 | 0.157 | 0.696 | -0.008 | -0.033 | 2 | 1 |
| non-visual | 0.155 | 1.028 | 0.163 | 0.729 | +0.044 | -0.013 | 1 | 0 |
| answer-stating | 0.199 | 1.305 | 0.159 | 1.040 | +0.068 | +0.000 | 1 | 2 |
| asserted 'There is X.' | 0.210 | 1.390 | 0.174 | 0.922 | +0.056 | +0.019 | 1 | 4 |

### Support and veto per caption, all matched items (208 items, 78 photos)

| Caption | Count | `support_all` = `ld_clean - ld_ko_all` | `veto_all` = `ld_ko_all - ld_blur` | `drop_h` = `ld_clean - ld_blur` | DJ's drop | `drop_h` minus DJ's drop | `support_all` over `drop_h` |
|---|---|---|---|---|---|---|---|
| no caption | 208 items, 78 photos | +9.30 [+7.96, +10.71] | +4.57 [+3.35, +5.76] | +13.87 [+12.07, +15.72] | +13.85 [+12.05, +15.69] | +0.02 [-0.03, +0.07] | 67.1% [60.6, 73.9] |
| visual | 208 items, 78 photos | +11.79 [+10.18, +13.58] | -0.08 [-1.27, +1.09] | +11.71 [+10.08, +13.44] | +11.68 [+10.06, +13.39] | +0.03 [-0.02, +0.08] | 100.7% [91.1, 111.4] |
| inferable | 208 items, 78 photos | +11.13 [+9.78, +12.52] | +0.84 [-0.46, +2.23] | +11.97 [+10.44, +13.56] | +11.92 [+10.40, +13.49] | +0.06 [+0.01, +0.10] | 93.0% [82.5, 104.2] |
| unrelated | 208 items, 78 photos | +14.29 [+12.86, +15.82] | -3.04 [-3.97, -2.10] | +11.25 [+9.78, +12.73] | +11.22 [+9.78, +12.69] | +0.02 [-0.03, +0.09] | 127.1% [117.8, 137.9] |
| non-visual | 208 items, 78 photos | +10.95 [+9.58, +12.39] | +0.97 [-0.14, +2.06] | +11.92 [+10.41, +13.50] | +11.86 [+10.38, +13.43] | +0.06 [+0.01, +0.11] | 91.9% [83.6, 101.3] |
| answer-stating | 208 items, 78 photos | +1.89 [+0.74, +3.11] | +10.75 [+9.65, +11.87] | +12.64 [+11.07, +14.23] | +12.57 [+11.01, +14.16] | +0.07 [+0.01, +0.13] | 15.0% [6.4, 22.7] |
| asserted 'There is X.' | 208 items, 78 photos | +2.69 [+1.54, +3.88] | +9.89 [+8.66, +11.13] | +12.58 [+10.97, +14.21] | +12.54 [+10.95, +14.16] | +0.04 [-0.02, +0.09] | 21.4% [13.3, 28.7] |

### 2 x 2, original image, all matched items: mean score (`ld_clean`, `ld_ko_allbut`, `ld_ko_evidence`, `ld_ko_all`)

| Caption | box readable, rest readable | box readable, rest blocked | box blocked, rest readable | box blocked, rest blocked |
|---|---|---|---|---|
| no caption | +8.79 [+7.41, +10.21] | +9.37 [+7.89, +10.93] | +3.32 [+2.09, +4.59] | -0.51 [-0.76, -0.28] |
| visual | +6.54 [+5.13, +8.01] | +6.24 [+4.75, +7.83] | +1.53 [+0.26, +2.84] | -5.25 [-6.27, -4.24] |
| inferable | +6.59 [+5.31, +7.94] | +6.02 [+4.58, +7.59] | +1.92 [+0.70, +3.23] | -4.55 [-5.65, -3.35] |
| unrelated | +3.78 [+2.44, +5.09] | +3.58 [+2.07, +5.12] | -1.49 [-2.64, -0.32] | -10.52 [-11.37, -9.65] |
| non-visual | +7.71 [+6.40, +9.08] | +7.88 [+6.50, +9.36] | +2.71 [+1.33, +4.11] | -3.24 [-4.15, -2.28] |
| answer-stating | +13.86 [+12.80, +14.95] | +15.00 [+14.01, +16.03] | +9.81 [+8.69, +10.94] | +11.97 [+11.26, +12.66] |
| asserted 'There is X.' | +13.52 [+12.42, +14.67] | +14.04 [+12.95, +15.17] | +8.98 [+7.86, +10.13] | +10.83 [+10.36, +11.29] |

### 2 x 2, blurred image, all matched items: mean score (`ld_blur`, `ld_blur_ko_allbut`, `ld_blur_ko_evidence`, `ld_ko_all`)

| Caption | box readable, rest readable | box readable, rest blocked | box blocked, rest readable | box blocked, rest blocked |
|---|---|---|---|---|
| no caption | -5.08 [-6.29, -3.80] | -4.58 [-5.49, -3.64] | -5.27 [-6.51, -4.00] | -0.51 [-0.76, -0.28] |
| visual | -5.17 [-6.20, -4.14] | -5.95 [-6.94, -4.95] | -5.28 [-6.31, -4.26] | -5.25 [-6.27, -4.24] |
| inferable | -5.39 [-6.39, -4.35] | -5.93 [-6.86, -4.95] | -5.22 [-6.24, -4.17] | -4.55 [-5.65, -3.35] |
| unrelated | -7.47 [-8.56, -6.31] | -9.23 [-10.13, -8.29] | -7.70 [-8.79, -6.54] | -10.52 [-11.37, -9.65] |
| non-visual | -4.20 [-5.38, -3.03] | -4.65 [-5.57, -3.72] | -4.08 [-5.30, -2.86] | -3.24 [-4.15, -2.28] |
| answer-stating | +1.21 [+0.03, +2.43] | +3.93 [+2.82, +5.03] | +1.71 [+0.51, +2.98] | +11.97 [+11.26, +12.66] |
| asserted 'There is X.' | +0.95 [-0.24, +2.14] | +2.74 [+1.82, +3.67] | +1.20 [-0.04, +2.46] | +10.83 [+10.36, +11.29] |

### Blurred image, all matched items: paired differences

| Caption | `ld_blur_ko_evidence - ld_blur_ko_allbut` | `ld_blur - ld_blur_ko_evidence` (reading the blurred patch) | `ld_blur - ld_blur_ko_allbut` (reading the rest) |
|---|---|---|---|
| no caption | -0.69 [-1.75, +0.36] | +0.20 [-0.11, +0.54] | -0.50 [-1.40, +0.43] |
| visual | +0.67 [-0.25, +1.62] | +0.11 [-0.14, +0.40] | +0.78 [-0.08, +1.67] |
| inferable | +0.71 [-0.31, +1.72] | -0.16 [-0.50, +0.18] | +0.54 [-0.33, +1.40] |
| unrelated | +1.53 [+0.75, +2.31] | +0.23 [+0.04, +0.45] | +1.76 [+1.07, +2.46] |
| non-visual | +0.56 [-0.41, +1.56] | -0.12 [-0.43, +0.20] | +0.44 [-0.42, +1.35] |
| answer-stating | -2.22 [-3.26, -1.17] | -0.50 [-0.91, -0.08] | -2.72 [-3.56, -1.87] |
| asserted 'There is X.' | -1.54 [-2.64, -0.44] | -0.25 [-0.66, +0.16] | -1.79 [-2.67, -0.92] |

### Support and veto per caption, present, primary (88 items, 55 photos)

| Caption | Count | `support_all` = `ld_clean - ld_ko_all` | `veto_all` = `ld_ko_all - ld_blur` | `drop_h` = `ld_clean - ld_blur` | DJ's drop | `drop_h` minus DJ's drop | `support_all` over `drop_h` |
|---|---|---|---|---|---|---|---|
| no caption | 88 items, 55 photos | +12.16 [+10.67, +13.73] | +6.98 [+5.38, +8.55] | +19.14 [+16.84, +21.45] | +19.12 [+16.85, +21.41] | +0.02 [-0.06, +0.08] | 63.5% [57.9, 69.7] |
| visual | 88 items, 55 photos | +14.76 [+12.66, +17.15] | +1.98 [+0.44, +3.52] | +16.74 [+14.59, +18.87] | +16.72 [+14.59, +18.83] | +0.03 [-0.05, +0.10] | 88.2% [79.5, 97.4] |
| inferable | 88 items, 55 photos | +13.57 [+11.66, +15.67] | +3.29 [+1.55, +4.93] | +16.86 [+14.79, +18.95] | +16.74 [+14.70, +18.80] | +0.13 [+0.05, +0.20] | 80.5% [71.7, 90.3] |
| unrelated | 88 items, 55 photos | +16.35 [+14.42, +18.37] | -1.17 [-2.35, -0.02] | +15.19 [+13.21, +17.20] | +15.18 [+13.21, +17.19] | +0.01 [-0.07, +0.09] | 107.7% [100.1, 116.3] |
| non-visual | 88 items, 55 photos | +13.61 [+11.93, +15.43] | +3.11 [+1.75, +4.44] | +16.73 [+14.69, +18.70] | +16.64 [+14.63, +18.58] | +0.09 [+0.01, +0.16] | 81.4% [74.5, 88.9] |
| answer-stating | 88 items, 55 photos | +4.63 [+3.02, +6.37] | +12.80 [+10.96, +14.64] | +17.43 [+15.34, +19.38] | +17.39 [+15.32, +19.33] | +0.04 [-0.06, +0.13] | 26.5% [18.3, 35.1] |
| asserted 'There is X.' | 88 items, 55 photos | +4.79 [+3.52, +6.13] | +12.83 [+11.12, +14.52] | +17.62 [+15.53, +19.70] | +17.62 [+15.56, +19.68] | +0.00 [-0.10, +0.09] | 27.2% [21.1, 33.3] |

### 2 x 2, original image, present, primary: mean score (`ld_clean`, `ld_ko_allbut`, `ld_ko_evidence`, `ld_ko_all`)

| Caption | box readable, rest readable | box readable, rest blocked | box blocked, rest readable | box blocked, rest blocked |
|---|---|---|---|---|
| no caption | +11.67 [+10.17, +13.22] | +12.02 [+10.09, +13.96] | +4.47 [+2.77, +6.26] | -0.50 [-0.88, -0.14] |
| visual | +8.85 [+7.26, +10.52] | +8.72 [+6.98, +10.54] | +2.32 [+0.50, +4.25] | -5.91 [-7.52, -4.29] |
| inferable | +8.66 [+7.13, +10.24] | +8.38 [+6.53, +10.28] | +2.40 [+0.48, +4.43] | -4.91 [-6.81, -2.94] |
| unrelated | +5.56 [+4.15, +7.03] | +5.60 [+3.72, +7.62] | -0.90 [-2.24, +0.53] | -10.79 [-11.90, -9.68] |
| non-visual | +10.02 [+8.50, +11.56] | +10.46 [+8.64, +12.27] | +3.73 [+1.77, +5.78] | -3.59 [-5.04, -2.13] |
| answer-stating | +16.02 [+14.74, +17.30] | +16.63 [+15.27, +18.03] | +9.85 [+8.09, +11.62] | +11.39 [+10.12, +12.65] |
| asserted 'There is X.' | +15.82 [+14.57, +17.12] | +16.34 [+14.90, +17.77] | +9.37 [+7.61, +11.17] | +11.04 [+10.26, +11.82] |

### 2 x 2, blurred image, present, primary: mean score (`ld_blur`, `ld_blur_ko_allbut`, `ld_blur_ko_evidence`, `ld_ko_all`)

| Caption | box readable, rest readable | box readable, rest blocked | box blocked, rest readable | box blocked, rest blocked |
|---|---|---|---|---|
| no caption | -7.47 [-9.11, -5.84] | -4.87 [-6.01, -3.71] | -8.55 [-10.13, -6.91] | -0.50 [-0.88, -0.14] |
| visual | -7.89 [-9.14, -6.61] | -6.51 [-7.90, -5.04] | -8.77 [-10.02, -7.48] | -5.91 [-7.52, -4.29] |
| inferable | -8.20 [-9.68, -6.75] | -6.52 [-8.05, -4.98] | -8.96 [-10.41, -7.49] | -4.91 [-6.81, -2.94] |
| unrelated | -9.63 [-10.85, -8.41] | -9.80 [-10.89, -8.65] | -10.33 [-11.50, -9.11] | -10.79 [-11.90, -9.68] |
| non-visual | -6.71 [-8.16, -5.27] | -4.89 [-6.31, -3.37] | -7.44 [-8.89, -5.99] | -3.59 [-5.04, -2.13] |
| answer-stating | -1.41 [-2.96, +0.24] | +3.59 [+2.29, +4.96] | -2.47 [-4.02, -0.75] | +11.39 [+10.12, +12.65] |
| asserted 'There is X.' | -1.80 [-3.34, -0.26] | +2.86 [+1.73, +4.01] | -2.85 [-4.39, -1.25] | +11.04 [+10.26, +11.82] |

### Blurred image, present, primary: paired differences

| Caption | `ld_blur_ko_evidence - ld_blur_ko_allbut` | `ld_blur - ld_blur_ko_evidence` (reading the blurred patch) | `ld_blur - ld_blur_ko_allbut` (reading the rest) |
|---|---|---|---|
| no caption | -3.68 [-5.22, -2.04] | +1.07 [+0.56, +1.69] | -2.61 [-3.93, -1.19] |
| visual | -2.26 [-3.48, -1.00] | +0.88 [+0.46, +1.41] | -1.38 [-2.49, -0.24] |
| inferable | -2.44 [-3.93, -0.89] | +0.76 [+0.30, +1.33] | -1.68 [-2.90, -0.39] |
| unrelated | -0.53 [-1.63, +0.56] | +0.70 [+0.37, +1.08] | +0.17 [-0.75, +1.11] |
| non-visual | -2.56 [-3.93, -1.13] | +0.74 [+0.30, +1.25] | -1.82 [-2.98, -0.60] |
| answer-stating | -6.05 [-7.59, -4.46] | +1.05 [+0.47, +1.69] | -5.00 [-6.35, -3.65] |
| asserted 'There is X.' | -5.70 [-7.17, -4.22] | +1.05 [+0.52, +1.65] | -4.65 [-6.00, -3.37] |

### Split for R2b and R5

| What | Value |
|---|---|
| primary set | 88 items, 55 photos |
| items used (one per photo) | 50 |
| discovery | 25 |
| held-out | 25 |
| per tercile, discovery | 9, 8, 8 |
| per tercile, held-out | 8, 9, 8 |
| `box_area` tercile edges | 0.051, 0.185 |
| mean `box_area`, discovery and held-out | 0.138, 0.154 |

### Gate values

| Value | Result |
|---|---|
| D under `none`, present, primary (88 items, 55 photos) | +7.34 [+5.73, +9.13] |
| D under `none`, present, all (131 items, 68 photos) | +6.05 [+4.85, +7.38] |
| D under `none`, items with a valid control set (162 items, 74 photos) | +5.30 [+4.34, +6.38] |
| mean C under `asserted`, present, primary | +3.96 [+3.34, +4.60] |
| mean C under `asserted`, present, all | +3.93 [+3.43, +4.44] |
| mean C under `asserted`, all matched items | +4.45 [+3.94, +4.99] |
| mean C under `asserted`, absent partners (198 items, 77 photos) | +4.99 [+4.56, +5.42] |
| mean C under `asserted`, absent partners, no ambiguous (170 items, 75 photos) | +5.13 [+4.69, +5.58] |
| mean `loss_evidence` over mean DJ's drop, `none`, present, primary | 37.6% [29.5, 47.2] |
| mean `loss_evidence` over mean `support_all`, `none`, present, primary | 59.2% [46.9, 72.3] |
| mean `loss_evidence` over mean DJ's drop, `none`, present, all | 41.7% [33.6, 51.4] |
| mean `loss_evidence` over mean `support_all`, `none`, present, all | 50.9% [41.6, 60.7] |
| mean `loss_evidence` over mean DJ's drop, `none`, items with a valid control set | 43.0% [34.9, 52.6] |
| mean `loss_evidence` over mean `support_all`, `none`, items with a valid control set | 59.5% [48.7, 72.3] |
| mean `loss_evidence` over mean DJ's drop, `none`, all matched items | 39.5% [33.8, 45.7] |
| mean `loss_evidence` over mean `support_all`, `none`, all matched items | 58.8% [49.9, 68.8] |

### Versions 1 to 4 scored for E1, E2, E3 and E3b

The sets: primary (88 items, 55 photos); present, all (131 items, 68 photos); valid control set (162 items, 74 photos, no other filter); all 208 matched items, where D is not defined and the raw `loss_evidence` is given. A row is scored on the primary set unless it names another set.

| Version | Exp. | Prediction | Primary set | Other sets | Result |
|---|---|---|---|---|---|
| 1 | E1 | Evidence knockout flips 30–50% of yes answers. Control boxes flip under 10% | 35.2% [25.3, 45.1]; control 0.0% | Present, all: 28.2% [20.7, 35.9], control 0.6%. All 170 matched items that say yes: 27.1% [19.8, 34.1] | Met on the primary set. On the two wider sets the flip share is 2 to 3 points under the range |
| 1 | E1 | In 15–30% of items, knocking out everything except the box costs more than knocking out the box | 20.5% [12.0, 29.2] | Present, all: 26.7% [18.4, 35.5]. Valid control set: 26.5% [19.1, 33.9]. All 208: 25.0% [18.7, 31.8] | Met in every set |
| 1 | E2 | Unrelated text (T1) leaves D within noise of no caption | change in D -0.78 [-1.31, -0.29]; D at 89.4% of `none` | Present, all: -0.58 [-0.97, -0.21]. Valid control set: -0.59 [-0.95, -0.25]. Raw loss, all 208: -0.21 [-0.62, +0.24] | Not met on D: the interval of the change excludes 0 in all three sets. The raw loss on all 208 is within noise |
| 1 | E2 | Own non-visual text (T2) lowers mean D by 10–25%, mostly in items with high text predictability. Spearman between text predictability and D is −0.3 to −0.5 | D lower by 12.4% [6.5, 18.2]. Change in the upper half of `text_pred` -1.38, in the lower half -0.44, difference -0.94 [-2.09, +0.11]. Spearman -0.08 [-0.16, -0.01] over all item-captions, -0.25 within `nonvisual` | D lower by 10.8% [5.4, 16.1] on present, all and by 11.8% [6.6, 17.0] on the valid control set. Raw loss, all 208: lower by 8.4% [2.7, 14.2]. Halves on present, all: difference -1.08 [-1.90, -0.29]. Spearman -0.09, -0.06 and, raw on all 208, -0.12 | Partly. Size met on D; the raw loss on all 208 falls by 8.4%. The fall is larger in the upper half, and the interval of the difference includes 0 on the primary set. Spearman not met |
| 1 | E2 | Adding inferable text (T3) gives the lowest D short of answer-stating. Shape: 60% a gradual fall, 25% a threshold, 15% flat | `none` 7.34; `visual` 6.52, `inferable` 6.34, `unrelated` 6.56, `nonvisual` 6.43; `answer` 6.33, `asserted` 6.69 | `inferable` against the other three: 5.19 against 5.40 to 5.48 (present, all); 4.57 against 4.68 to 4.73 (valid control set); raw loss, all 208: 4.67 against 5.01 to 5.26 | Order met in every set, by margins inside the intervals. Under every caption D is 86 to 91% of `none` on the primary set |
| 1 | E2 | Answer-stating text (T4) gives D near zero | +6.33 [+4.67, +8.13], 86.2% of `none` | Valid control set: +4.63 [+3.64, +5.72], 87.2%. Raw loss, all 208: +4.05 [+3.24, +4.87], 74.0% | Not met |
| 1 | E3 | Relay share is under 20% for T1–T3 | `unrelated` 4.7% [1.4, 8.1], `nonvisual` 4.5% [-0.5, 10.8], `inferable` -2.4% [-12.4, 4.2] | All 208: 4.4%, 0.2%, 1.2% | Met |
| 2 | E1 | Under `none`, evidence knockout costs 4–10 log-odds on average, below DJ's blur drop of 13.9, and flips 25–50% of yes answers. Control sets cost under 1.5 and flip under 5% | `loss_evidence` +7.19 [+5.71, +8.84] against DJ's drop +19.12 on the same items; flips 35.2%; `loss_ctrl` -0.15 [-0.37, +0.05]; control flips 0.0% | Valid control set: +5.19 [+4.26, +6.20], `loss_ctrl` -0.11. All 208: +5.47 [+4.64, +6.34] against DJ's +13.85; flips 27.1% of the 170 that say yes; control flips 0.6% | Met in every set |
| 2 | E2 | D under `answer` and `asserted` is at least 80% of D under `none` | 86.2% [76.0, 96.0] and 91.1% [84.5, 97.6] | Present, all: 87.4% [78.0, 96.4] and 90.4% [84.6, 96.2]. Valid control set: 87.2% [77.2, 97.1] and 91.4% [85.5, 97.2]. Raw loss, all 208: 74.0% [65.1, 82.9] and 83.0% [77.6, 88.3] | Met on D in every set. By the raw loss on all 208, `answer` is under the line |
| 2 | E2 | `visual`, `inferable`, `nonvisual` and `unrelated` each lower mean D by 5–20%, `unrelated` by at least as much as the photo's own captions | lower by 11.3%, 13.7%, 12.4% and 10.6% | Present, all: 9.5%, 14.2%, 10.8%, 9.6%. Valid control set: 10.8%, 13.8%, 11.8%, 11.1%. Raw loss, all 208: 8.4%, 14.6%, 8.4%, 3.8%. DJ's net drop on the primary set: 13.4%, 12.0%, 12.8%, 20.4% | Partly. Sizes met on D. `unrelated` does not lower D by as much as the photo's own captions: it lowers D least of the four on the primary set, and the raw loss on all 208 by 3.8% |
| 2 | E2 | Spearman between `text_pred` and D over item-captions is between −0.2 and +0.2 | -0.083 [-0.162, -0.006] | Present, all: -0.090 [-0.155, -0.031]. Valid control set: -0.060 [-0.119, -0.002]. Raw loss, all 208: -0.121 [-0.172, -0.070] | Met in every set |
| 2 | E3 | Relay share is under 20% for every caption, and under 10% with no caption | `none` 4.4% [0.6, 8.1]; `visual` 1.6%, `inferable` -2.4%, `unrelated` 4.7%, `nonvisual` 4.5%; `answer` 62.3% [54.5, 69.4]; `asserted` 71.1% [66.7, 75.6] | All 208: `none` 4.1%; 0.2%, 1.2%, 4.4%, 0.2%; `answer` 59.9% [53.5, 66.2]; `asserted` 68.2% [61.4, 74.6] | Partly. Met with no caption and under the four captions that do not state the answer. Not met under `answer` and `asserted` |
| 2 | Validation | Under `none`, per-item Spearman between `loss_evidence` and DJ's blur drop is 0.4–0.7. Spearman between `ld_ko_all` and DJ's text-only score is above 0.7 | +0.14 [-0.10, +0.37] | All 208: +0.52 [+0.39, +0.63]. Text-only, all 208: +0.75 [+0.67, +0.81] with no caption, 0.82 to 0.98 under the six captions | Met on the 208 matched items. The first is not met within the primary set |
| 2 | E3b | K-cap brings LD to within 1.0 of the item's no-caption LD on average. C is +4 to +7 under `answer` and `asserted`. The interaction is within ±2 | mean of `ld_kc` minus the clean no-caption score +0.20 to +0.72 over the six captions; mean absolute gap 0.65 to 1.14, over 1.0 under `nonvisual` only. C +4.10 [+3.14, +5.06] and +3.96 [+3.34, +4.60]. Interaction -1.11 and -0.69 | Present, all: C +3.61 [+2.85, +4.32] and +3.93 [+3.43, +4.44]; interaction -0.80 and -0.55. All 208: gap +0.28 to +0.75, absolute 0.66 to 1.18; C +4.75 [+4.08, +5.42] and +4.45 [+3.94, +4.99]; interaction -1.50 and -0.89 | Mostly. K-cap met on the signed mean, and for five of six captions on the mean absolute gap. Interaction met. C is inside the range for both captions on all 208, for `answer` only on the primary set (`asserted` is 0.04 under it), and for neither on present, all |
| 3 | E1 | Under `none`, within the 78 items DJ checked, mean `loss_evidence` on items with another X outside the boxes (`d1` is `yes`, 55 items) is less than half its value on items with none (`d1` is `no`, 14 items) | not a primary-set row | The 78 checked items: +3.09 [+2.08, +4.22] against +5.06 [+2.76, +7.99]; ratio 0.61 [0.32, 1.20]. `drop_h` for the same groups: +3.89 against +13.67 | Not met. The direction is as predicted; the interval of the ratio includes 0.5 and 1 |
| 3 | E3b | `interaction` is between −3 and −1: C is larger when the evidence is blocked than when it is readable | `answer` -1.11 [-1.85, -0.36]; `asserted` -0.69 [-1.17, -0.20] | Present, all: -0.80 [-1.37, -0.25] and -0.55 [-0.90, -0.19]. All 208: -1.50 [-2.05, -0.99] and -0.89 [-1.24, -0.58] | Partly. Negative under both captions in every set, with intervals that exclude 0. Inside the range under `answer` on the primary set and on all 208, and not under `asserted` |
| 4 | E2 | Under `answer` and `asserted`, mean `loss_evidence` is larger than the whole-image loss under the same caption (1.89 and 2.69) | differences +1.54 [-0.87, +3.88] and +1.67 [-0.31, +3.60] | All 208, the set the row names: +4.05 against +1.89, difference +2.16 [+0.84, +3.43]; +4.54 against +2.69, difference +1.85 [+0.63, +3.05] | Met on all 208. Same sign on the primary set, where the intervals include 0 |
| 4 | E2 | D under `answer` and `asserted` is at least 60% of D under `none` | 86.2% and 91.1% | Valid control set: 87.2% and 91.4%. Raw loss, all 208: 74.0% and 83.0% | Met in every set |
| 4 | Blurred image, `answer` | Mean `ld_blur_ko_evidence` is lower than mean `ld_blur_ko_allbut` | -2.47 against +3.59, difference -6.05 [-7.59, -4.46] | All 208: +1.71 against +3.93, difference -2.22 [-3.26, -1.17] | Met |

The Validation row is not one of E1, E2, E3 or E3b; it is scored here because this run settles it. In the four-caption rows the order is `visual`, `inferable`, `nonvisual`, `unrelated`.

### Folder sizes under `/insomnia001/depts/edu/users/ryc2126/` (job 14403450, 01:29, read only)

| Folder | Allocated MiB |
|---|---|
| `hf/` | 64,125 |
| `vlm_context/` | 16,814 |
| `code/` | 7,027 |
| `.cache/` | 6,139 |
| `outputs/` | 1 |
| `logs/` | 1 |
| `data/` | 1 |
| `conda/` | 1 |
| plain files directly in the folder | none |
| total | 94,104 |

Inside the three large folders (job 14403714, 02:55, read only):

| Folder | Allocated MiB |
|---|---|
| `hf/hub/blobs/` | 62,650 |
| `hf/hub/models--tianhux2--gemma3-4b-it-plt/` | 1,472 |
| `hf/hub/models--google--gemma-3-4b-it/`, `hf/xet/`, `hf/hub/.locks/` | 6 in all |
| `code/vlm-circuit-tracing/` | 7,027 |
| `.cache/uv/` | 6,139 |

| Quota at 02:40 | Used MiB | Limit MiB | In doubt MiB | Free once in doubt is counted |
|---|---|---|---|---|
| `edu` fileset (all users of the department) | 15,718,155 | 15,728,640 | 10,478 | 7 MiB |
| home, user quota | 479 | 51,200 | 1,569 | 49,152 MiB (51.5 GB) |

## 16 Dec. V1 Stage 0: preflight and freeze

`internals/V1_BRIEF.md` replaces tasks R2b to R6 of `internals/BRIEF.md`.

| Item | Value |
|---|---|
| Branch and HEAD before this commit | `rach/internals`, `97ec996`, working tree clean |
| Unit tests | job 14451267, `internals/tests/test_harness.py`, RTX A6000 (ins089), 2 min 26 s: all 17 tests pass, 100 of 100 checks |
| GPU queue | that job waited 55 min for a card (submitted 23:15, started 00:10) |
| Home quota | 1,086 MiB used of 51,200 MiB, 1,729 MiB in doubt: 50.7 GB free. Limit for V1: 8 GB |
| Predictions | version 5 in `internals/predictions.md`, with scoring notes |
| GPU hours used by V1 so far | 0.04 of 16 |

Reachable from a compute node (srun job 14457293, ins075):

| What | Result |
|---|---|
| `images.cocodataset.org` | yes: `val2017.zip` 815,585,330 bytes, `annotations_trainval2017.zip` 252,907,541 bytes |
| CHAIR synonym list (`LisaAnne/Hallucination`, `data/synonyms.txt`) | yes: 80 lines |
| DJ's `dark_visual_knowledge/configs/run.json` | yes, in `djpaul-dev/vlm_context` on `main`: Qwen3-VL-8B at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, which is also the current revision |
| DJ's 8B scores | not in R0's download (it took the 4B folder only). On his Hugging Face dataset at the commit R0 used: `erase.shard0.jsonl`, `erase.shard1.jsonl`, `textonly.jsonl`, 9.0 MB |

Deviations from the brief, decided before any V1 job:

| Point | What is done | Reason |
|---|---|---|
| Name of the COCO category `skis` | `pair of skis` | `data._np("skis")` reads it as singular, so `data.question` gives "Is there a skis in this image?" |
| 8B parity (Stage 6 step 4) | DJ's three 8B score files are downloaded to `~/vlm_context_data/dj` | the parity stop would otherwise be skipped |
| Numbered checks of Stage 3 | run as one job on the first 20 present items; the four shards start only if it passes | a failed check then costs minutes, not four shards |
| Donor states in Stage 4b | once per donor as written if the states under `none` and `asserted` are equal; otherwise captured once per caption | states are bf16, where one step at 1.0 is 0.0078, so "within 1e-3" can only mean equal |

## 16 Dec. V1 Stage 1: FSA tables T0 to T6 and the audit pack

| Job | What | Result |
|---|---|---|
| 14457400 | `v1_fsa_tables.py`, first run | stopped by its own check: 24 of 25 values of section 1 reproduced, `answer` control flips 0.22% against 0.0% (see below) |
| 14457490 (srun) | every reading of "control flips" side by side on `knockout.parquet` | the reading, not the data, makes the difference |
| 14457522, 14457523 | reruns pinned to one node | cancelled before they started: the pin put the expected start at 17:55 |
| 14457529 | `v1_fsa_tables.py` | all 26 check values reproduced; reading the output showed a wrong group in T6 (below) |
| 14457617 | `v1_fsa_tables.py`, final | `FSA TABLES OK`: 26 of 26 check values, 828 numbers. The files in `internals/report/v1/` are from this job |
| 14457401 | `v1_audit_pack.py`, 17 min 31 s | `AUDIT PACK OK` |

- GPU hours: none. Total for V1: 0.04 of 16.
- Control flips. The brief gives 0.0% under `answer` and does not say how an item with several control sets is counted. Control set 1 alone gives 0.0% (127 items), and so does the mean score of an item's valid sets (150 items). The scoring notes of version 5, frozen before this, average over every valid set: 0.22% of 150 items, from one set of one item (`2017877268_A0_P`, set 2, score -0.07). The check now tests the two readings that can give the brief's number. T2 and P1 keep the frozen reading, which counts every valid set and so can only be stricter for P1's limit than control set 1 alone here.
- T6 bug, fixed before this commit: the pooled absent group and the 25 partners with the verdict `absent` had the same name, so the pooled numbers were printed twice and the checked group not at all. The pooled group is now "every absent item", the verdict groups "not checked", "checked: absent", "checked: ambiguous".
- Audit pack (replaced on 17 December, see that entry), in `internals/audit/`: `fsa_audit.zip` (not in git; 55.0 MB, `index.html` and 286 JPEGs, 78 photos), `fsa_audit_blind.tsv` (416 rows: 208 with boxes, 162 of them with control boxes; 208 as text), `fsa_audit_blind_dj.tsv` (142 rows, 26 photos), `fsa_audit_key.tsv`. Every picture on the page is in the zip; three boxed photos were looked at. An invalid control set is never used, so its boxes are not drawn.
- The sheet asks about the same X twice on the same photo in 5 cases (which ones are present is in the key; the list that stood here was taken out on 17 December because annotators read this log). These are separate items in DJ's data, with their own captions and boxes.
- The command to fetch the pack is in the entry of 17 December.

Changes to shared code in this commit:

| File | Change |
|---|---|
| `internals/base.py` (new) | the parts of `harness.py` that need no torch, moved unchanged, so that CPU jobs skip that import. New: `grow`, `ring_sets` (sets grown by one cell) |
| `internals/harness.py` | imports those parts; new `k_relay`; `targets` also takes the grown sets. Not run on a GPU yet: the unit tests run again before any scoring |
| disk guard | 8 GB, from section 4 of the V1 brief (5 GB before) |
| `internals/.gitignore` | part files and the audit zip stay out; `internals/data/` is let in, which the root `.gitignore` would drop |

## 16 Dec. V1 Stage 2: COCO items

| Job | What | Result |
|---|---|---|
| 14457297 | `internals/slurm/03_coco_download.sh`, 29 min 32 s | `COCO DOWNLOAD OK`: 5,000 images (5,000 JPEG files), 80 categories, 36,781 instance annotations, 25,014 captions. Checksums in `~/vlm_context_data/coco/manifest.json`. Both zips deleted |
| 14457305 (srun), 14457317 | which categories read badly in DJ's question builder | the first hit its 5 min limit while importing the environment from scratch (509 s on a cold node) |
| 14457417, 14457479, 14457939, 14457999, 14458366, 14458414, 14458454, 14458497 (srun) | how the phrases occur in the val2017 captions; which words the matcher misses. Captions and labels only | 14457939 and the three after 14457999 stopped on errors in my script or lists; the last one is the final state |
| 14457530 | `v1_coco_items.py` | hit its 30 min limit while still importing |
| 14457663 | the same, on a warm node, 19 min 5 s | finished; replaced (below) |
| 14458545 | the same with the final phrase lists, 1 min 0 s | `COCO ITEMS OK`. The files in `internals/data/` are from this job |

- GPU hours: none. Total for V1: 0.04 of 16.
- Result: 1,000 present and 1,000 absent items on 1,000 images, cap 40 (the largest category has 36), 521 absent items `far` and 479 `cooccur`. Every step with its count: `internals/data/coco_build_report.md`. The token grid computed from the image size equals the processor's own on all 1,000 images.
- The sheet with 20 random items (`internals/report/v1/coco_boxes_check.jpg`) was looked at: the red boxes are on X, control boxes off it. The file is on disk and not in git: it shows Flickr photos under mixed licences, and the repo is public. `git add -f` adds it if wanted.
- The item list was built twice, both times before any model saw a COCO image. Ranking the words that are over-represented in captions the first list called silent showed misses: people and activities that imply X ("skier", "surfer", "video game"), plurals ("fruits", "bookshelves"), spellings ("brief case"). One of these could have made skis an absent object on a photo of a skier. The present items, their boxes and the draw did not change. `human_silent` changed or went missing for 107 items, and 477 absent objects changed, most of them because the random `far` draw has other candidates.

Deviations from the brief:

| Point | What is done | Reason |
|---|---|---|
| Phrase lists | CHAIR's list, split per category into phrases that name X, phrases that may refer to X or imply it, and phrases that hold a word of X and mean something else. Matching is per category, longest phrase first | "orange", "ski", "desk" and "glass" are in CHAIR as synonyms and often mean something else in these captions |
| `human_silent`, `other_image`, absent objects | need a caption with no phrase of the first two kinds, so stricter than "does not name X" | a caption about a skier is not silent on skis |
| `cooccur` | a same-supercategory candidate that never shares an image with X in val2017 does not count as one (89 of 2,839 images) | otherwise the "most often together" rule returns a pair that is never together |
| Two FSA negations | "two barns" and "two ships" give "There are no barns." and "There are no ships." | "There are no two barns." means something else |

## 16 Dec. V1 Stages 3 to 6: checks before the runs

| Job | What | Result |
|---|---|---|
| 14459031 (CPU) | the worker, the run scripts and the merges on one image per data set in float32; the locks with three processes | finished in 5 min 4 s; nothing of it is kept |
| 14457621 | `v1_checks.py`, 9 min 38 s: unit tests, numbered checks of Stage 3, checks of Stage 4 | `ALL V1 CHECKS PASS` |
| 14459433, first 4 min | the 8B: unit tests, parity with DJ's scores | `ALL UNIT TESTS PASS`, `8B PARITY OK` |
| 14457298 | `internals/slurm/04_download_8b.sh`, 52 min 20 s (CPU) | `Qwen/Qwen3-VL-8B-Instruct` at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, the revision DJ pinned |

Unit tests: 16 of 16 pass on the six test items, with the 4B and with the 8B. Tests 14 to 16 are new: the relay block and the direct block together equal the full block; the sets grown by one cell equal a dilation computed another way; swapping the text positions before the image changes nothing, swapping every position gives the donor's score.

Numbered checks of section 8, 4B, first 20 present items:

| Check | Comparisons | Largest gap | Limit |
|---|---|---|---|
| 1. Clean score, vision output reused against not reused | 128 | 0 | 1e-4 |
| 1b. Blurred, grey-filled and blank grey image: their vision output in the original's prompt, against no reuse | 384 | 0 | 1e-4 |
| 2. Every image token blocked: blurred and blank grey image against the original | 256 | 0 | 1e-3 |
| 3. Block with an empty target set, against clean | 128 | 0 | exact |
| 4. Top token is yes or no, clean rows | 248 | 100% | at least 99% |
| 5. Relay block and direct block together, against the full block on E | 128 | 0 | exact |
| Section 9: `ld_patch_all` against `ld_blur` (20 images of S400) | 53 | 0 | 1e-3 |
| Section 9: positions before the image swapped, against the recipient's own score | 73 | 0 | 1e-3 |

8B parity, 50 FSA present items, clean pass, against DJ's published scores:

| Caption | Rows | Median gap | 90th percentile | Largest | Same sign | Mean here, DJ |
|---|---|---|---|---|---|---|
| `none` | 50 | 0.209 | 0.545 | 0.934 | 100% | +8.77, +8.81 |
| `asserted` | 50 | 0.144 | 0.553 | 1.004 | 100% | +16.11, +16.03 |
| both (limits: median 0.3, sign 97%) | 100 | 0.185 | 0.552 | 1.004 | 100% | +12.44, +12.42 |

Deviations from the brief:

| Point | What is done | Reason |
|---|---|---|
| Shards | no fixed shards. `v1_worker.py` cuts the work into pieces of 20 images (FSA: 8), and any number of jobs take the next open piece. A failed test or check stops every job of that model | the A6000 queue is long and irregular; a job that is stopped loses a few minutes |
| 4b, donor states | captured under each caption, not once per donor: 4 more passes per item | the states at the image positions do not depend on the caption, but in bf16 the rounding does: between `none` and `asserted` 76% to 81% of the entries differ on the five test items, by at most 160 on states of up to 7,500. In float32 (CPU, one item) the largest difference is 0.005. With the same caption, `ld_patch_all` equals `ld_blur` exactly |
| Checks of section 9 | run on every item, not on the first 20 | they cost nothing |
| Stage 6 | its jobs run beside those of Stages 3 to 5 | the model was there and cards were free |

## 16 Dec. V1 Stage 3: COCO core run, Qwen3-VL-4B

| Job | What | Result |
|---|---|---|
| 14459429, 14459430, 14459431, 14459432 | four `v1_worker.py` jobs for Stages 3, 4 and 5 of the 4B, 12:45 to 13:48 (ins091, ins083, ins081, ins080) | 61, 61, 61 and 62 min, all end with `V1 WORKER OK`: 96 pieces (50 COCO, 20 diagnostics, 26 FSA), no stop file |
| 14459766 | merges of Stages 3, 4 and 5 (CPU), 17 s | `MERGE OK`, `DIAG MERGE OK`, `MERGE OK` |

- GPU hours: 4.08 for the four jobs, of which Stage 3 2.17 (estimate 3), Stage 4 0.69 (estimate 1.5), Stage 5 1.20 (estimate 1.5), loading the model 0.02. Total for V1 without the 8B: 4.28 of 16 (0.04 in Stage 0, 0.16 in job 14457621).
- `internals/results/v1/coco_core_qwen3-vl-4b.parquet`, 0.94 MB: 12,270 rows, 6,270 present (1,000 items) and 6,000 absent (1,000 items), 1,000 images. Present captions: 1,000 rows each, except `human_names` 690 and `human_silent` 580. 116,432 passes.
- Top token is yes or no in 100% of the 12,270 rows, in each of the four passes that store it (clean, every image token blocked, blank grey image, no image in the prompt).
- 248 rows were scored in two jobs (14457621 and the first piece of 14459429, both on ins091): the two copies are equal.

## 16 Dec. V1 Stage 4: diagnostics on S400, Qwen3-VL-4B

Jobs and GPU hours: in the entry of Stage 3 (0.69 h, 39,014 passes).

| File | Rows | What |
|---|---|---|
| `internals/results/v1/coco_diag_qwen3-vl-4b.parquet`, 0.23 MB | 2,513 (400 items) | 4a visible tokens, 4b state swaps from blurred images, 4c swaps of text positions |
| `internals/results/v1/coco_attn_qwen3-vl-4b.parquet`, 2.76 MB | 608,544 (36 layers) | 4d attention shares |

| Check | Rows | Largest gap | Limit |
|---|---|---|---|
| `ld_clean` against the core table | 2,513 | 0 | 1e-3 |
| `ld_ko_all` against the core table | 1,600 | 0 | 1e-3 |
| `ld_blur` against the core table | 1,487 | 0 | 1e-3 |
| rows scored in two jobs (14457621, 14459429): 123 of 4a to 4c, 29,664 of 4d | | 0 | 1e-3 |

- The checks of section 9 (`ld_patch_all` equals `ld_blur`; swapping the positions before the image changes nothing) ran on every item, and a failure stops the jobs. None failed.
- 4a, k = 64: one item has fewer than 64 cells outside its boxes; it has no value there.

## 16 Dec. V1 Stage 5: FSA additions, Qwen3-VL-4B

Jobs and GPU hours: in the entry of Stage 3 (1.20 h, 29,284 passes).

- `internals/results/v1/fsa_core_qwen3-vl-4b.parquet`, 0.27 MB: 2,704 rows, 1,872 present (208 items, nine captions) and 832 absent (208 items, four captions), 78 photos. `knockout.parquet` is not changed.
- Against `knockout.parquet`: 1,872 shared rows, 20 shared columns (9 scores, 11 counts), largest gap 0 in every column (limit 1e-3).
- Top token is yes or no in 100% of the 2,704 rows, in each of the four passes that store it.

## 16 Dec. V1 Stage 6: second model, Qwen3-VL-8B

| Job | What | Result |
|---|---|---|
| 14459433, 14459561, 14459562 | three `v1_worker.py` jobs with the 8B, 12:47 to 13:58 (ins081, ins091, ins090) | 71, 67 and 65 min, all end with `V1 WORKER OK`: unit tests, parity, 50 COCO pieces, 20 pieces of 4a; no stop file |
| 14459767 | merges (CPU), 12 s | `MERGE OK`, `DIAG MERGE OK` |

- GPU hours: 3.39 (estimate 5): core run 2.89, 4a 0.43, tests and parity 0.06, loading the model 0.01. Total for V1: 7.67 of 16.
- `internals/results/v1/coco_core_qwen3-vl-8b.parquet`, 0.94 MB: 12,270 rows on the same items and captions as the 4B, 116,432 passes. Top token is yes or no in 100% of the rows, in each of the four passes that store it.
- `internals/results/v1/coco_diag_qwen3-vl-8b.parquet`, 0.11 MB: 1,600 rows (4a, 400 items), 15,992 passes. `ld_clean` and `ld_ko_all` against the core table: largest gap 0 on 1,600 rows each.
- Unit tests and parity with DJ's published scores: in the entry "checks before the runs". 4b to 4d were not run on the 8B (the brief asks for 4a only).

## 16 Dec. V1 Stage 7: analysis and report

| Job (CPU) | What | Result |
|---|---|---|
| 14462289, 14462450 (srun) | `v1_analyze.py` on the 4B tables, while the 8B ran | `V1 ANALYZE OK`; used to find display faults |
| 14462637, 14462750 | the same on all tables | `V1 ANALYZE OK` |
| 14462369, 14462728, 14462778 (srun) | first versions of the recheck | agree, except the one interval end below |
| 14462854 | `v1_recheck.py` | `V1 RECHECK OK` |
| 14462882 | `v1_analyze.py`, final, 57 s | 3,798 numbers; the files in `internals/report/v1/` are from this job. All 14 tables are byte-identical to the rechecked ones |

- GPU hours: none. Total for V1: 7.67 of 16 (Stage 0 0.04, checks 0.16, Stages 3 to 5 4.08, Stage 6 3.39).
- Report: `internals/report/v1/V1_RESULTS.md`, `tables/T0.csv` to `T12.csv`, `figs/F1` to `F6` (all six looked at).
- `v1_recheck.py` imports nothing from `internals/`, and has its own set definitions and bootstrap. 64 rows of T12 and 52 values outside it: largest gap 5e-6, the rounding of the CSV files. Interval ends differ by at most 3.0% of the interval's width, except one: the upper end of the 8B's yes rate on the grey image is 1.60% in the first recheck and 1.71% in T12, one item in 935, the smallest step that share can take.

Claims, scored by the rules frozen in version 5 (set `main`):

| Claim | Rows | Tag (COCO, 4B) | COCO, 4B | COCO, 8B | FSA, 4B (model-made labels) |
|---|---|---|---|---|---|
| C1 | P1, P2, P3 | CONFIRMED | D over D under `none`: `asserted` 1.04 [1.02, 1.05], `human_names` 0.75 [0.71, 0.78] | 1.02 [0.99, 1.04], 0.82 [0.78, 0.86]; met | `asserted` 0.90 [0.85, 0.96]; met |
| C2 | P4 | CONFIRMED | +22.1 points [+19.4, +24.8] | +12.1 [+10.1, +14.2]; met | +8.5 [+3.9, +13.8]; met |
| C3 | P5 | NOT CONFIRMED | push over the all-visible push: nothing visible 4.00, region only 0.59 [0.54, 0.64] (limit 0.65), rest only 0.87 | 5.20, 1.02, 0.99; met | 2.75, 1.06, 1.15; met |
| C4 | P6 | CONFIRMED | +23.78 [+23.58, +23.97] | +29.17 [+29.04, +29.31]; met | +20.18 [+19.12, +21.28]; met |
| C5 | P7, P8 | CONFIRMED | +0.97 [+0.79, +1.15] (limit 2.0); `far` yes 1.0%, blocked 100% | +2.33 [+2.14, +2.52]: P7 not met; P8 met | -1.03 [-1.72, -0.30]; P7 met, no P8 |

- P1 to P7 get the same verdicts on `all` as on `main`, in all three runs. P8 is defined on every `far` item.
- Guesses: E1, E3, E4 and E6 right. E4 only just: 0.209 [0.206, 0.212] against 0.20. E5 wrong: 0.38 against at least 0.40, and 0.08 against at least 0.15. E7 wrong: the 8B meets 7 of 8 rows.

Changed after the first numbers were seen (display only; no number, set or limit changed):

| What | Change |
|---|---|
| Bullet E1 | leads with the push of `negated` (-19.80), not with the ratio of `mention`. Both were coded as parts of E1 before the run, both are in T12 |
| T2, ratios | the difference of two shares is printed in points; a ratio with an interval under 0.02 wide gets a third decimal |
| T0, T6 | T0 also counts the FSA partners left out as checked and found present; T6 also has the pooled push of every caption on absent items |
| F4, F5, F6 | note on what "all" holds; attention in percent; items per panel |
| Limits | one added (the size of a push depends on where the score starts), one reworded after measuring it (median box area 10.4% of the image with `human_names`, 5.9% without) |

## 17 Dec. Audit pack rebuilt in two pages (Rach)

Why: the first pack gave away the expected answer to `x_visible`. Its sheets had a `kind` column, and only the present questions came with a boxed picture. No answer had been filled in yet. This replaces the pack described in section 6 of the V1 brief.

| Job (CPU) | What | Result |
|---|---|---|
| 14485352 | `v1_audit_pack.py`, first build, 3 min 24 s | `AUDIT PACK OK`. Replaced: next to a square photo the questions stood far from the picture |
| 14485371 (srun) | check of that build | one line failed: the red lines read as only 49% red at the lowest box |
| 14485372 (srun) | test of the reader on that build | cancelled in the queue, because the pack was about to be built again |
| 14485380 (srun) | that line again | the check was wrong, not the picture: it read the outermost pixel of the line, where JPEG dims the colour. Read 1.5 px further in, the lowest box is 100% red in the final check |
| 14485397 (srun) | final build, check of the pack, test of the reader, 9 min 10 s | `AUDIT PACK OK`, `PACK CHECK OK`. Reader test: 26 of 27 lines pass, the other is the next job. The files in `internals/audit/` are from this job |
| 14485428 (srun) | why `v1_fsa_tables.py` without `--audit` no longer gave the committed `fsa_r2` tables | not from today: the script of 16 December gives the same three files. `v1_tables.py` changed in Stage 7 and these tables were not made again. The job is marked failed: my script stopped on an error of its own after printing this |
| 14485433 | `v1_fsa_tables.py` | `FSA TABLES OK`, 26 of 26 check values. `fsa_r2.csv` and `fsa_r2_tables.md` are from this job: the 828 earlier numbers are unchanged, 16 are new (T6, pooled push of four captions), and differences of shares are printed in points |

- GPU hours: none. Total for V1: 7.67 of 16.
- Page 1, `page1.html`: 416 questions on 78 photos, each photo plain with its questions beside it. Photos and questions are shuffled with seed 0. The function that writes the page is given row, photo, LCCN and X, and nothing else.
- Page 2, `page2.html`: the 208 rows that have boxes, 162 of them with control boxes. It opens folded, with only the note to finish and save page 1 first. It has its own row numbers.
- Sheets: `fsa_audit_p1.tsv` (`row, photo, lccn, x, x_visible, notes`, 416 rows), `fsa_audit_p2.tsv` (`row, photo, lccn, x, all_instances_boxed, controls_clean, notes`, 208 rows), and `fsa_audit_p1_dj.tsv` and `fsa_audit_p2_dj.tsv` for the same 26 photos as before (142 and 71 rows). `photo` is new, so that DJ can find the 26. The two old sheets are deleted.
- `fsa_audit_key.tsv` holds both row numbers and the number of control sets drawn. It is not in the zip, and the `scp` pattern leaves it out.
- New rules on the pages: an X that is asked twice on a photo gets the same answer twice; `all_instances_boxed` is `unclear` if no X is seen at all; page 1 answers stay as they are once page 2 is open.
- Checked on the finished files against DJ's item list: with row and X taken out, all 416 questions of page 1 have the same markup; its only pictures are the 78 plain photos; pages, sheets and key agree row by row; all 281 red and 585 blue boxes are where they should be. A present question comes before an absent one in 47% of the pairs on a photo (random orders: 43% to 57%). Both pages were looked at in Firefox, cut down to three photos. That ran on the login node, 7 times for 6 to 9 s, because the compute nodes have no browser.
- What is left: every photo has as many present as absent questions, because the items are matched. The pages do not say so, but an annotator who knows the design could use it.
- `v1_fsa_tables.py --audit PAGE1 PAGE2 [--audit2 PAGE1 PAGE2]` reads both sheets of an annotator and joins them through the key. The rule for a verified item is unchanged. It also reads sheets saved with commas or semicolons or as UTF-16, prints the rows with an empty answer, and stops on swapped or mixed-up sheets, missing or repeated rows and values other than yes, no, unclear.
- Test with made-up answers: the old script on the old sheets and the new script on the new sheets give byte-identical tables and the same kappas. Without `--audit` the two scripts also give the same files.
- `v1_audit_pack.py` stops if a sheet in `internals/audit/` is no longer blank, so a rebuild cannot overwrite answers.
- `--audit` recomputes T0 to T6 of R2's table. The FSA rows of `V1_RESULTS.md` come from `v1_analyze.py`, which does not read the audit.
- To fetch the pack, on the Mac: `scp 'ryc2126@insomnia.rcs.columbia.edu:/insomnia001/home/ryc2126/vlm_context/internals/audit/fsa_audit[._][zp]*' .` The earlier command, with `{a,b}` inside the quotes, fails with OpenSSH 9, which does not expand braces; this one was tried in both of scp's modes.
- After the audit, with the four sheets copied back to `internals/audit/`: `sbatch internals/slurm/cpu_py.sh internals/scripts/v1_fsa_tables.py --audit internals/audit/fsa_audit_p1.tsv internals/audit/fsa_audit_p2.tsv --audit2 internals/audit/fsa_audit_p1_dj.tsv internals/audit/fsa_audit_p2_dj.tsv`

## 17 Dec. Audit: verified set fixed, `box_on_x` added, `v1_analyze.py` reads the sheets (Rach)

No sheet was filled in before this: all four were blank, and the two page 1 sheets are unchanged.

| Job (CPU) | What | Result |
|---|---|---|
| 14485896 (srun) | red boxes per item and plural X, for the wording of `box_on_x` | 164 items have one red box, 44 have two to six; 54 have a plural X |
| 14485907 | `v1_audit_pack.py`, 4 min 11 s | `AUDIT PACK OK`. The files in `internals/audit/` are from this job |
| 14485918 (srun) | check of the pack | `PACK CHECK OK` |
| 14485919 (srun) | test of `--audit` on made-up answers, first run | every number agrees. One line of the test itself was wrong: it counted the header lines of two tables |
| 14485969, 14485979 (srun) | the commands at the end of this entry, in a copy of the repo with made-up sheets | `FSA TABLES OK`, `V1 ANALYZE OK`. The copy is deleted |
| 14486002, 14486005 (srun) | both scripts without `--audit`, in the repo | all 25 files in `internals/report/v1/` have the checksums they had before |
| 14486001 (srun) | the test again, on the committed code | `T13 TEST OK`, 104 of 104 checks |

- GPU hours: none. Total for V1: 7.67 of 16.
- Rules: the addendum of 17 December at the end of `internals/predictions.md`. Nothing above it changed (same checksum).
- `box_on_x` is a new question on page 2. The rule for a verified item needs to know whether the red box is on X, and the two old questions do not say it. Both page 2 sheets have one more column.
- The pack of commit `4fdb140` is replaced: fetch the zip and the sheets again. The scripts stop at a page 2 sheet without `box_on_x`.
- The line on answering from the photo alone is on both pages. No picture changed, and neither did the page 1 sheets and the key.
- `internals/v1_audit.py` (new) reads the sheets, makes the sets `verified` and `strict` and computes the kappas, for both scripts.
- `v1_analyze.py --audit PAGE1 PAGE2 [--audit2 PAGE1 PAGE2]` adds one section, T13, to `V1_RESULTS.md`: the 14 FSA rows of T12 that belong to C1 to C5, and P8's two yes rates on the absent items of FSA, for `main` and `all`, on every item, `verified` and `strict`. It also writes `tables/T13.csv`, `T13_sets.csv` and `T13_agreement.csv`. The only other change it makes to the report is the line on the audit under Limits.
- `v1_fsa_tables.py --audit` now writes its tables twice, with names ending in `_verified` and `_strict` (before: `_audited`, with the rule that is now `strict`).
- `v1_tables.py`: "present minus absent" can be held to pairs of which both items are there, and a set of one or no item no longer stops the script. Neither changes a number without `--audit`.
- Test with made-up answers, nine cases (two annotators, one annotator, all as labelled, all blank, one pair, one item, few verified, only items that say no without a caption, only absent items): values, intervals, items and photos of all 576 audited rows equal those of separate code with its own reader, rule, formulas and bootstrap (largest gap 5e-6, the rounding of the CSV files). Kappas and counts agree too. In every case T0 to T12 are byte-identical, and the report without the new section and that one line is the committed report.
- Swapped annotators, swapped pages and an old page 2 sheet stop the scripts before anything is written. Eight ways a spreadsheet program may save a sheet read the same.
- Without `--audit2` the rows are computed too, and the report says that they are not yet the sets of the addendum.

After the audit, on the Mac, in the folder with the filled-in sheets:

    scp fsa_audit_p1.tsv fsa_audit_p2.tsv fsa_audit_p1_dj.tsv fsa_audit_p2_dj.tsv ryc2126@insomnia.rcs.columbia.edu:/insomnia001/home/ryc2126/vlm_context/internals/audit/

Then on Insomnia:

    cd ~/vlm_context
    A=internals/audit/fsa_audit
    for s in v1_fsa_tables v1_analyze; do
      srun -n 1 -A edu -p short --cpus-per-task=2 --mem=8G --time=00:30:00 bash internals/slurm/cpu_py.sh \
        internals/scripts/$s.py --audit ${A}_p1.tsv ${A}_p2.tsv --audit2 ${A}_p1_dj.tsv ${A}_p2_dj.tsv
    done

## 18 Dec. The audit test run again after a lost connection, and kept in the repo (Rach)

The session of 17 December lost its connection while the last test ran. On 18 December nothing was missing in the repo: job 14486001 had ended with exit 0 at 05:53:36, the two commits of the entry above (`97e547c`, `9dafb1b`) were made 19 s later, and the working tree was clean. The login node was restarted that evening (22:25). That emptied my scratch folder on it, and with it the test script and its output.

| Job (CPU) | What | Result |
|---|---|---|
| 14509321 (srun) | `internals/scripts/v1_audit_recheck.py`, 14 min 49 s | `T13 TEST OK`, 104 of 104 checks |
| 14509395 (srun) | every row of the 189 shard tables in `internals/results/v1/parts/` against the six committed tables, 7 min 24 s | five tables hold exactly the rows of their shard files. For `coco_diag_qwen3-vl-8b` the columns differ: next two jobs |
| 14509566 (srun) | that table | its 20 shard files have 13 more columns, all empty: the 8B ran part a only. The job is marked failed: my script then stopped on an error of its own, it took text columns for numbers |
| 14509588 (srun) | that table again | on the 18 columns of the committed table all 1,600 rows are equal |

- GPU hours: none. Total for V1: 7.67 of 16.
- `internals/scripts/v1_audit_recheck.py` (new) is the test of job 14486001, put together again from the record of the session: the first version (job 14485919) and the two changes of 17 December, to its own count of rows and for the eight file formats. Its header is new, and it takes the path of the repo from its own place.
- Same result as on 17 December: nine cases, 576 audited rows equal to the separate code (largest gap 5e-6), and without `--audit` the report, T0 to T12, the figures and the three `fsa_r2` files byte-identical.
- The output is in `logs/v1_audit_recheck.out`, in home and not in git, so that a restart of the login node cannot take it.
- The test fits the repo as it is before the audit: sheets as built, a report without T13. After `--audit` has been run in the repo, its comparison with the report in `internals/report/v1/` no longer holds.
- Also checked: the four sheets are blank and equal to the committed ones; the zip is the one of job 14485907 (written 05:12 on 17 December, before the pack check) and holds the two pages, 78 and 208 pictures and no key; `97e547c` added 26 lines to `predictions.md` and removed none.
- Not in git, each on purpose: the zip (55.1 MB, rule of the V1 brief), `report/v1/coco_boxes_check.jpg` (photo licences), the job logs in `logs/` (121 files), and `results/v1/parts/`. The shard tables there hold no value that is not in a committed table (jobs above). The 169 timing files there give the GPU hours and passes by stage in the entries of Stages 3 to 6 (their sums: 2.17, 0.69, 1.20, 2.89 and 0.43 h).
- Left out of the entry above: on 17 December both pages were looked at in Firefox again, cut down to three photos. That ran 3 times on the login node, because the compute nodes have no browser.
- On the login node on 18 December: reading the record of the session to get the test back (48 MB, a few seconds each time), and listings of files and of git objects.

## 20 Dec. Audit: what yes, unclear and no mean on page 1, one more line on page 2, and the set `not_contradicted` (Rach)

No sheet was filled in before this: all four were blank, and they came out of the rebuild byte-identical.

| Job (CPU) | What | Result |
|---|---|---|
| 14538637 | `v1_audit_pack.py`, 14 s | `AUDIT PACK OK`. The zip in `internals/audit/` is from this job |
| 14538641 (srun) | `internals/scripts/v1_audit_pack_check.py`, 31 s | `PACK CHECK OK`, 38 of 38 checks |

- GPU hours: none. Total for V1: 7.67 of 16.
- Why: many X are roles or functions that a photo alone cannot confirm ("applicant", "father", "community center"), and page 1 did not say whether that is yes, no or unclear.
- Page 1: under the line on `x_visible` there are now three lines that say what yes, unclear and no mean. Page 2: one more line, on what to judge the boxes against after an unclear, placed before the three questions. Both are Rach's words and are quoted in the second addendum at the end of `internals/predictions.md`.
- Only the two pages changed. The 286 pictures are those of 17 December (same checksums). The four sheets and the key are byte-identical, so git shows no change in `internals/audit/`. Without the new lines the builder gives the two pages of 17 December byte for byte.
- The zip of 17 December is replaced: fetch it again, with the command of the entry of 17 December. Sheets fetched before can be used as they are.
- Second addendum in `predictions.md`, 38 lines added and none changed: the wording, and a third set, `not_contradicted`. The code for the set comes in the next commit.
- `internals/scripts/v1_audit_pack_check.py` (new) is the check of the pack that ran from my scratch folder on 17 December, with the wording of 20 December in its last part. Its output is in `logs/v1_audit_pack_check.out`.
- Both pages were looked at in Firefox, cut down to three photos. That ran 3 times on the login node, because the compute nodes have no browser.
- Correction to the entry of 18 December: the restart of the login node did not empty my scratch folder. The folder is local to each login node. The session of 18 December ran on `2402-login-002`, and the files were on `2402-login-001`, where they still are. The test script there is byte-identical to the one put together again on 18 December.

## 20 Dec. `not_contradicted` in the code, the tables, T13 and the test (Rach)

| Job (CPU) | What | Result |
|---|---|---|
| 14538668 (srun) | `v1_audit_recheck.py` with the third set, 15 min 12 s | 163 of 174 checks. The other 11 are one check, once per case: a step label of mine had the word "holds", which the test keeps out of the T13 section because T12 uses it for its verdicts |
| 14538677 (srun) | the test again with that label reworded, 15 min 6 s | `T13 TEST OK`, 174 of 174 checks |

- GPU hours: none. Total for V1: 7.67 of 16.
- `internals/v1_audit.py` makes the third set by the rule of the second addendum. `verified` and `strict` are made by the same lines as before.
- The table of the audited sets has seven steps now, from every item down to `strict`. Each step keeps a part of the one before, and the code stops if one does not.
- T13 has one more pair of columns: every item, not contradicted, verified, strict. `T13.csv` and `T13_sets.csv` hold the third set too. `v1_fsa_tables.py --audit` writes a third set of files, with names ending in `_not_contradicted`.
- Without `--audit` nothing changes: the report, T0 to T12, the figures and the three `fsa_r2` files are byte-identical (the first four checks of the test).
- The test has eleven cases, two of them new: unclear on page 1 for every item, and one annotator who says yes or no where the other says unclear. In every case the three sets equal a rule written again in the test, item by item. In eight cases their sizes are also those counted by hand, for example 416, 274 and 274 in the second new case, where 142 items are on the shared photos.
- All 1,056 audited rows equal the separate code in value, interval, items and photos (largest gap 5e-6, the rounding of the CSV files).
- One line added at the end of the second addendum, with the sheets still blank: an empty answer is an empty `x_visible` or, for a present item, an empty `box_on_x`.
- The outputs of the test are named by job now: `logs/v1_audit_recheck-14509321.out` (18 December), `-14538668.out` and `-14538677.out`.
- The commands after the audit are those of the entry of 17 December, unchanged.
