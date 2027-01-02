# LOG

Chronological log of runs, estimates, failures and decisions (newest at the bottom).

## 2026-12-13

- Read the brief and ~/vlm_context/RESULTS.md (rounds 1-3) in full.
- LatentLens (arXiv 2602.00462, github.com/McGill-NLP/latentlens) checked: a training-free
  nearest-neighbour lens against a precomputed index of contextual text-token embeddings. Pre-built
  index exists for Qwen3-VL-8B only (32 GB); none for Qwen3-VL-4B or Gemma-4. It returns phrase
  descriptions, not a presence decision. Decision: linear probes + logit-lens readout (see AUDIT.md).
- Disk: /insomnia001 (shared) 2.9T/3.0T used, 149 GB free. Activations kept in bf16, mean-pooled,
  image positions only for caption-free units. Budget < 25 GB.
- sklearn is not in the env; probes are written in torch (no package installs).
- build_items.py: 6973 units; splits 210/70/70 photos (seed 0).
- Smoke (job 14392141, Qwen-4B, 42 units, L40): lens L at the last layer = L (max diff 5e-4);
  L vs vlm_context cache r = 0.9999, median |diff| 0.13 (batch composition), signs all agree.
  Image-token states captioned vs none differ by up to 2% (relative) in padded batches: added
  scripts/invariance.py (batch size 1 vs padded-batch noise reference) to settle it.
- Pilot jobs (invariance + extract 50 items/source + patch 6 items/source, layer step 4):
  Qwen-4B 14392204, Gemma-12B 14392205, Qwen-8B 14392206. Estimate ~0.3 GPU-h each.
- Pilot Qwen-4B (job 14392237, 5.6 min, 768 units at ~6 units/s; 36 patch pairs at 0.22 pairs/s).
  Gemma/8B pilots (14392238/9) crashed after the invariance step (output dir not created) - fixed.
- Invariance (Qwen-4B, job 14392322): image-position states caption vs none, relative Frobenius
  per layer: bf16 7-9%, fp32 0.4-1.8e-5; asking about another object: exactly 0; exact rerun: 0;
  padded batch (bf16) 20-90%, fp32 1e-4. => the image positions are caption-invariant up to
  floating-point precision; bf16 differences are numerical and grow with sequence length/padding.
- Pilot readout found a confound: a probe trained on original vs object-blurred images learns
  "a region is blurred" (image-mean probe calls 50-76% of unedited natural-absent photos present).
  Fix: added random-box-blur control variants (present stays present, borrowed-absent stays
  absent) and train on {orig, control} (present) vs {object-blurred, borrowed absent orig/control}
  (absent). The blur-only probe is kept as a documented contrast (readout.py --train blur_only).
- Proceeding past the Phase-0 gate without review, per the overnight instruction ("get this done
  without supervision"); AUDIT/PLAN written first, pilot numbers recorded in AUDIT.md section 4.
- Main extraction submitted: 8971 units x 3 models, 3 shards each (est. Qwen-4B 0.4, Gemma 0.5,
  Qwen-8B 0.7 GPU-h; ~28 GB of activations). Gemma/8B invariance checks submitted.
- Patching submitted: val+test pairs (~900/model), layer step 3, sets last/x/suffix, 4 shards per model (est. ~1.5 GPU-h per model).
- Rescue jobs (base/instr/see/visual, val+test) submitted for 3 models; est. ~0.5 GPU-h each.
- extract shard bug (filler lookup built after sharding) killed Qwen-4B shard 0 (14392393); fixed, resubmitted.
- RESULTS.md section 0 (pre-registered rules) written ~03:20 before any main-run readout. Caveat: the Phase-0 pilot readout (blur-only contrast, 50 items) printed a test AUC on 6 test pairs; no rule was tuned on it.

## 2026-12-13 (morning)
- Queue: ~2,900 jobs pending in short; my jobs sat 3 h before any started. Priority order set with
  `nice` on my own jobs only: extraction 0, Qwen-4B patch 10, Gemma patch 20, rescue 30, 8B patch 40.
- Qwen-4B extract shard 2 (14392395) COMPLETED, 8:53. Gemma extract shards 0/1 (14392396/7) started
  06:14 on H100s, ~7 units/s.
- Added scripts/analyze_patch.py (val->test layer choice per the section-0 rule; similarity-based
  layer choice, rule fixed before looking at data: earliest layer where the X-token cosine distance
  captioned vs caption-free reaches 50% of its max; dark vs lost rescue). Added the B3 cross-tab to
  analyze_rescue.py. Both smoke-tested on the pilot outputs (n far too small to read).
- build_handcheck.py rerun: same 280 rows (task/ref hash unchanged); span rows now list `misc`.
  Wrote handcheck/README.md, README.md, configs/run.json.
- Note: meta.json from extract records revision 'None' (the env does not pin it); the revisions in
  configs/run.json come from the local HF cache snapshot ids.
- cpu_run.sh launched 2 identical tasks per srun (8 hyperthreads allocated, no -n). Outputs are
  deterministic, so both wrote the same bytes, but to be safe: added `-n 1`, reran Qwen-8B Stage A and
  compared checksums with the double-task run. Gemma Stage A will be rerun the same way.
- Gemma sanity: L vs the vlm_context cache, n=6642: median |diff| 0.25 but p95 11.0, max 28.6, sign
  agreement 0.966. About 9% of erased/constructed units differ by > 3 logits, including caption-free
  original images (e.g. 2017715462_A1_P orig/none: -6.63 here vs +21.93 cached). Natural items agree
  (p95 0.8). The big differences cluster by photo. The prompts are identical; suspect: left padding
  in mixed-length batches (Gemma's image tokens use bidirectional attention). Batch-size-1 rescoring
  jobs submitted (Gemma 14393755, 8B 14393756) to settle which run is right. Gemma numbers are on
  hold until then.
- Qwen-8B: no overlap with the vlm_context cache (sanity step 2), so its L cannot be checked that way;
  the bs1 job checks it directly.
- Qwen-8B single-task rerun vs the double-task run: darklost tables, headline.json and lens_summary
  are byte-identical; probe_auc/validation/item_calls/thresholds differ in checksum (full-precision
  floats; the thread count changed from 8 to 4, so BLAS reduction order differs). The dark/lost counts
  are identical, so no call changed. The single-task outputs are the ones kept.
- Gemma bs1 check (14393755, 1.5 min): for 60 units, three readings were compared with batch-size-1
  scoring: my batched L, the vlm_context cache, and the unit in a 2-row padded batch. All four agree
  for most random units. Among the 30 worst disagreements:
  (a) mine wrong, bs1 = padded = cache (e.g. 2017715462_A1_P orig/none: mine -6.63, others ~+22);
  (b) **cache wrong**, mine = bs1 = padded (e.g. 2017696404_A0_P orig/answer: cache -4.05, others
      ~+19.2; 2017769921_A1_P blur/none: cache -5.73, others ~+16.9);
  (c) bs1 itself odd: 2017877277_A0_A orig/asserted bs1 = mine = -0.01 vs padded = cache = -21.2;
      2017759561_A0_P blur answer and asserted both exactly -0.99 at bs1 vs -21.3 padded/cache.
  So Gemma-4-12B scoring (bf16, default attention) is unstable on some inputs. The same input can
  give a confident answer or a near-zero degenerate one depending on batch composition. This also
  affects the original study's cached Gemma scores. Diagnosis jobs (same units, alone, twice): sdpa
  bf16 14394499, eager bf16 14394500, sdpa fp32 on H100 14394501 (~0.25 GPU-h total).
- Qwen-8B bs1 check (14393756): 60 random units, batched vs batch-size-1 |diff| median 0.13, max 0.34. Qwen-8B scores are sound.
- **Gemma diagnosis** (14394499 sdpa bf16, 14394500 eager bf16, 14394501 sdpa fp32 on H100; 40 units,
  each scored alone twice):
  - Every setting is deterministic.
  - Eager attention gives a confident Yes/No top token for all 40 units and matches the majority
    reading wherever the readings disagree.
  - SDPA (bf16 **and** fp32) returns degenerate outputs for some inputs: the answer-slot top token is
    'thought', 'e' or '-', with L near 0 (e.g. 2017877280_A1_P orig/none: sdpa 0.83, eager 21.99;
    2017877277_A0_A orig/asserted: sdpa -0.01, eager -21.27).
  - Which inputs are hit depends on sequence length and padding, so a batch can rescue or break a
    unit. It is not precision: fp32 does not fix it.
  - Conclusion: Gemma-4 with SDPA attention in transformers 5.26 is unreliable. The vlm_context cache
    (default attention) has wrong units too: 7 of these 40 differ from eager by > 3.
- Fix: dvk/common.py wraps the model loader when DVK_ATTN=eager is set (vlm_context code untouched);
  extract meta.json now records the attention implementation. Old Gemma run moved to
  outputs/gemma-4-12b-it/main_sdpa (kept for the record, not analysed). Cancelled my Gemma patch
  (14392411-14) and held rescue (14392421) jobs. Resubmitted with DVK_ATTN=eager: extract 14394951-3,
  patch 6 shards 14394954-9, rescue 14394960. Est. GPU: extract 0.6, patch 2.5, rescue 0.6 GPU-h.

## 2026-12-13 14:20 — Gemma eager extraction complete
- 14394951/2/3 all COMPLETED (~4.3 min each on GPU; ≈0.22 GPU-h total). meta.json records attn=eager.
- Launched Gemma Stage A CPU analyses (sanity vs original cache, cache_diff, readout, darklost, layers, flip) → logs/gemma_eager_stageA.log.
- Audit 14394965 (12B eager) running; 14394966 (E4B eager), 14394967 (E4B sdpa) pending.

## 2026-12-13 ~14:25 — Audit 14394965 (Gemma-4-12B original cache vs eager rescore, bs1)
- COMPLETED in 0:51. 300 random cached erased units, rescored singly with DVK_ATTN=eager.
- n=300 |cache−rescored|>3: 0.037 (11); sign disagreement 0.030; median |diff| 0.291.
- Degenerate (non-Yes/No-family) top token: rescored 0.000; original cache 0.043.
- Reading: ~4% of the original 12B cache is SDPA-corrupted (L near 0, top token ' a' etc.); the rest agrees with eager.

## 2026-12-13 ~14:45 — Gemma Stage A (eager) done; RESULTS updated
- CPU job 14397432: sanity, cache_diff, readout, darklost, layers, flip. Log: logs/gemma_eager_stageA.log.
  - lens last vs L max 0.0015. Versus the original cache: median 0.257, p95 1.677, max 23.5, sign agreement 0.983; 224/6642 (3.4%) |diff| > 3.
  - Headline probe x layer 25: val 0.913, test 0.921.
- scripts/dev/cache_yesrate.py (CPU job 14397552): cache vs eager yes-rates move ≤ 2.4 pp per cell.
- Submitted 14397555 (Gemma batched-eager vs bs1-eager check, bs1_check.py with DVK_ATTN=eager, 30 min).
- RESULTS sections 1–4 now include Gemma; section 7 started (original-study notes).
- 14:50 Queue is congested (852 pending in short). Slurm's start estimates put patching and rescue at Dec 15–16. Reordered my own jobs:
  set Gemma patch shards 14394954–9 to nice 35, so the three rescue jobs (nice 30) run before them. The order is now
  Qwen-4B patch (10) → rescues (30) → Gemma patch (35) → Qwen-8B patch (40).

## 2026-12-13 17:00 — bs1 eager and E4B audits
- 14397555 (Gemma-12B bs1 check, eager, 1:06): mine vs bs1 median 0.188, max 2.002; padded vs bs1 median 0.201, max 2.154. Cache vs bs1 median 17.2 (n=50, a sample chosen for disagreement).
- 14394966 (E4B audit, eager, 3:19): n=300, |cache−rescored| > 3 0.007 (2), sign disagreement 0.010, median 0.296; degenerate top token 0 in both.
- 14394967 (E4B audit, sdpa) FAILED after 13 s: ValueError, Gemma4AudioModel does not support SDPA. Not resubmitted, because the result shows E4B cannot run the SDPA path.
- GPU time so far today for the checks: ≈0.1 GPU-h.

## 2026-12-13 18:50 — Qwen-4B patching and rescue done
- Patch 14392407–10 COMPLETED (11:12–11:38 each, ≈0.75 GPU-h total). Rescue 14392420 COMPLETED (23:46, ≈0.4 GPU-h).
- The queue moved much faster than squeue --start predicted (estimates said Dec 15).
- Qwen-8B rescue 14392422 is running. Running Qwen-4B analyze_layers, analyze_patch and analyze_rescue on CPU → logs/q4b_patch_rescue.log.
- 19:20 Qwen-4B analyses done (logs/q4b_patch_rescue.log). Added scripts/dev/crosstab_flipset.py (B3 on the flip set; CPU job 14399767).
  Wrote RESULTS sections 5 and 6 for Qwen-4B.
  The pre-registered dark > lost patching prediction is NOT supported, and the pre-registered similarity layer choice (9) gives ≤ 0 rescue.

## 2026-12-14 00:40 — all GPU jobs complete
- Qwen-8B patch 14392415–18: COMPLETED, 14:30–15:14 each (≈1.0 GPU-h). Qwen-8B rescue 14392422: 29:24 (≈0.5 GPU-h).
- Gemma patch 14394954–9: COMPLETED, 6:49–17:45 (≈1.1 GPU-h). Gemma rescue 14394960: 14:04 (≈0.25 GPU-h).
- All three models: 905 patch records each. Running the analyses for 8B and Gemma → logs/q8b_patch_rescue.log, logs/gemma_patch_rescue.log.

## 2026-12-14 ~01:00 — analyses complete
- 8B and Gemma analyze_layers, analyze_patch, analyze_rescue and crosstab_flipset ran → logs/q8b_patch_rescue.log, logs/gemma_patch_rescue.log.
- Gemma's pre-registered patch and B1 ratios are ill-defined (mean shift < 0, so Σshift ≈ 0).
  Added scripts/dev/patch_pushset.py (push-set ratio; all 3 models, CPU jobs) and reported it as a labelled deviation.
- Figures re-rendered, including fig_patch. RESULTS sections 5, 6 and 8 written.
- GPU total for this brief: 5.82 GPU-h over 47 dvk-* GPU jobs (sacct, elapsed × 1 GPU, from 2026-12-12).
- Not done: GEPA (deferred per brief); hand-check sheet awaits human labels (handcheck/); nothing committed or pushed.

## 2026-12-14 10:35 — hand-check labelling UI
- handcheck/ui/: build.py (blind sheet → rows.json and resized images), pack.py (images → 8 JSON packs), site/index.html.
  Only the BLIND sheet is used; no current labels reach the UI.
- Published as a private claude.ai artifact "Hand-check labeller" (slug dcbf5388-6c2c-4ed5-a5bb-7de3cd3cb80e).
  Labels are saved in its db, collection "labels", doc ids h1_<row> / h2_<row>, plus a TSV export.
  I reviewed all 289 images (contact sheets in handcheck/ui/review/) before publishing.

## 2026-12-16 ~02:45 — six-step plan, overnight (hand-check labelling paused by the user)
- Step 1 (steering without a clean run): scripts/steer_dirs.py (train-photo caption-push directions per layer, CPU),
  scripts/steer.py (subtract alpha*d at suffix positions, GPU), scripts/analyze_steer.py.
- Step 2 (Gemma late check): scripts/latecheck.py (zero-ablate attn/MLP block output, then single heads, at suffix positions).
- Step 3 (dark/lost robustness without hand labels): scripts/dev/darklost_robust.py (group, layer, threshold, blur-only probe).
- src/dvk/store.py: load_acts(mmap=True) option, so only the needed tensors are read (first srun attempts took >25 min loading; cancelled my own jobs 14453872-4).
- **Shared filesystem problems.**
  - Python imports took 10+ min on compute nodes (GPFS wait, cxiWaitEventWait).
  - The dvk-dirs jobs 14454049/50 computed the directions but FAILED at torch.save ("unexpected pos 64 vs 0").
    Cause: my user quota on the free fileset is 50 GB and usage is 114 GB (mmlsquota -u: hf cache 66 GB, dvk_outputs 41 GB).
    Writes larger than a few KB fail. Nothing was deleted.
  - Fix: new outputs go to dark_visual_knowledge/runs/ (home; W_ROOT / DVK_OUT_W in dvk/common.py).
    Existing outputs are still read from dvk_outputs. runs/ is in a new dark_visual_knowledge/.gitignore.
  - Cancelled my own 14454051 and 14454222-30 (dependants), plus 14454308-10 (would fail at write). Resubmitted as 14454436-50.
- Direction stats (Qwen-4B and 8B, from the failed-save log):
  - The mean caption effect at the suffix for FALSE captions is nearly parallel to that for TRUE captions (cos 0.96–0.98 at mid/late layers).
  - The conf direction (false − true) is stable across photo halves (cos ≈ 0.84–0.96).

## 2026-12-16 ~05:00 — all six steps queued
- Step 3 done (CPU, 14454739-41): RESULTS section 9. The dark-share level depends on the threshold; the threshold-free "moved" metric is added.
- Latecheck smoke 14453991 TIMEOUT at 20 min, still loading Gemma weights (slow GPFS). Resubmitted as 14454937 (1 h).
  - Mains chained after it: Gemma-12B 14454938-40, Qwen-8B 14454941-2, E4B 14454943-4 (val, 80 units per kind).
- Raised the time limits of my pending steer (3.5 h) and E4B extract (4 h) jobs. The eager array 14454454 now depends afterany on its smoke test.
- Step 4:
  - E4B pipeline: DVK_OUT_OVERRIDE=runs → smoke 14454683, then extract 14454684-7.
  - Downloads (14454679) into runs/hf_hub: lmms-lab/POPE 4db1276663df (parquet, 255 MB) and OpenGVLab/InternVL3-8B-hf (15.9 GB).
  - The larger-model arm is not possible this round: the free fileset is over quota and home has 50 GB.
  - scripts/pope_steer.py: POPE out-of-domain test with steering.
- Step 5: gepa 0.1.4 installed with pip --target runs/pylib (14454885).
  - scripts/gepa_run.py uses a local reflector (Qwen3-VL-8B, text only, T 0.7, seeded), so no data leaves the cluster.
  - Smoke 14454955, then mains for Qwen-4B 14454956, Qwen-8B 14454957 and Gemma-12B 14454958.
- Step 6: scripts/rerun_eager.py wraps the original run.py unchanged with eager attention. Smoke 14454453; array 14454454 (13 tasks, %4); outputs in runs/eager_rerun/.
- ~07:30 GPU queue: short has ~2000 pending jobs and only one of mine runs at a time; each job also spends 10–20 min loading weights from GPFS.
  To cut queue waits I consolidated my own jobs:
  - E4B extract 4 shards + smoke and InternVL extract 4 shards + smoke → one job each (14455762, 14455763).
  - Eager array 14454454 → 3 sequential jobs (14455764-6, slurm/eager_seq.sh).
  - Latecheck shards 14454938-44 → one job per model (14455767-9).
  - Lower-value jobs have Nice=50/100.
- Steering val preview (Qwen-4B, 269/403 units): conf direction at alpha ≤ 2 barely moves L (its norm is ~1/5 of push).
  Added val2 (conf alpha 4/8/16; 14455717-9). Pre-registered selection score: net = fix − broken. Added sel = dL_true − dL_false as a diagnostic.
- ~08:45 Qwen-4B val selection (analyze_steer --name val,val2 --select; pre-registered net = fix − broken):
  - push:21:2 — net 0.62, fix 0.71, broken 0.08;
  - conf:15:16 — net 0.69, fix 0.94, broken 0.25.
  - Post-hoc and labelled: conf:27:16 has the best selectivity (dL_false −4.3 vs dL_true −1.7, rescue 0.80, broken 0.03). It is added to the test configs.
  - Test 14456334: 40 configs, including 10 seeded random directions per selected config (null distribution), with --side.
  - POPE adversarial for Qwen-4B: 14456336.
- Gemma val steering: push set 27 / flip set 14. No config is selective. Random directions of |push| norm are destructive (true yes → no).
- GEPA smoke 14454955 OK (26 min). The seed prompt scored 1.0 on the tiny push-set sample, so gepa_run.py now trains on the FLIP set (balanced with true captions). The mains read the updated script.
- ~10:00 Failures, all fixed and resubmitted:
  - steer test 14456334/14456464/14456465 FAILED: --side merged dicts with tuple keys via dict(**). Fixed with {**a, **b}.
  - InternVL extract 14455763 FAILED: offline cache had no refs/main (downloaded by commit hash). Added refs/main for InternVL and POPE.
  - POPE 14456466 FAILED: no pyarrow in the env. pyarrow 26.0.1 installed to runs/pylib; POPE converted once to runs/pope/pope.jsonl + img/ (9000 rows, 3000 per category; scripts/dev/pope_convert.py). pope_steer.py reads those files.
- Gemma latecheck layers (14455767, 37 min): single-block zero ablations, 80 units per kind (val). Group ablations submitted: 14456684.
- ~13:00 Done:
  - Qwen-4B steer test 14456958 (75 min). Analysis rewritten with a vectorised photo bootstrap (the pandas version was too slow; I cancelled my own 14457528). RESULTS section 11.
  - Gemma latecheck groups 14456684 and Qwen-8B latecheck layers 14455768: RESULTS section 10.
  - E4B CPU chain 14457124 (readout, darklost, layers, robust, dirs; 2 h 11 min).
- Queued and waiting on the GPU queue: Qwen-8B/Gemma steer test, GEPA ×3, E4B steer val/val2, E4B latecheck, InternVL extract, POPE ×2, eager ×3.
- ~14:15 GPU use since 2026-12-16 00:00 (sacct -X, jobs with gres/gpu, elapsed × 1 GPU): 29 jobs, 14.26 GPU-h.
  This includes timeouts spent loading weights and the failed jobs listed above.
- Configs frozen: configs/run_round2.json and configs/versions_2026-12-16.txt (pip freeze from job 14462265).
- Local commit a6e6250 on a new branch dvk-round2: no co-author line, not pushed. runs/ is gitignored; the handcheck packs and images are gitignored.
- The scheduler estimates 2026-12-20 for all 14 queued GPU jobs (squeue --start). They stay queued and resume from their outputs.
- ~15:30 The queue moved after I lowered the time limits.
  - Done: InternVL extract 14456956 (42 min) and CPU chain 14463207; Gemma steer test 14456960 (15 min); E4B steer val 14457125; POPE 14461054/5 (4 min each).
  - Analyses: RESULTS 14a–c.
- Queued: InternVL steer val 14466160 (64 configs). Running: Qwen-8B steer test 14456959, E4B val2 14457126.
- ~17:50 Done:
  - Qwen-8B steer test 14456959 (78 min);
  - E4B steer test 14467065, POPE 14467066, latecheck 14455769;
  - InternVL steer val 14466160 (93 min).
  - RESULTS 14d–f. fig_steer re-rendered for 4 models; colours now follow the direction.
- Queued: InternVL test 14472068 and POPE 14472069; GEPA 14454956-8; eager reruns 14455764-6.
- ~20:05 InternVL steer test runs at 0.056 u/s (~3.3 h, over its 2:30 limit). Queued continuation 14477446 (afterany:14472068; steer.py skips finished uids).
- ~22:05 FAILURE, GEPA Qwen-4B 14454956: every reflection step failed with "'Adapter' object has no attribute 'propose_new_texts'".
  - gepa 0.1.4 reads that attribute directly. The smoke test never reached reflection (its scores were perfect), so this was not caught.
  - The output test.jsonl compares the seed prompt with itself and is unusable. It was renamed to runs/qwen3-vl-4b-instruct/gepa/main_noreflect_bug, not deleted.
  - Fix: class attribute `propose_new_texts = None` in scripts/gepa_run.py. Checked with the CPU self-test scripts/dev/gepa_selftest.py (fake reflector → a new candidate is accepted).
  - Qwen-4B resubmitted as 14481663. Qwen-8B and Gemma (still queued) will pick up the fixed script.
- ~23:50 FAILURE, InternVL steer-test continuation 14477446 on ins047: no unit finished in 85 min after loading. GPU at 0% util with 24.9 GB held; main thread at 100% CPU with no I/O (looks like a CUDA spin-wait).
  - CPU diagnostic scripts/dev/hang_diag.py (14483802): render + processor for the stuck unit take < 1 s, so the inputs are fine.
  - Cancelled my own 14477446. Resubmitted as 14483826 with --exclude=ins047; it resumes from 519/715 done units.
- ~00:20 Step 6 done:
  - eager reruns 14455764-6 (59.9 + 48.8 + 24.6 min);
  - original analyze.py / analyze_round3.py run unchanged with --out runs/eager_rerun/... (14483840);
  - comparison scripts eager_compare.py and eager_report_diff.py → RESULTS §16.
  - Two claims in ~/vlm_context/RESULTS.md weaken under eager attention (l.432 visual captions, l.275 Q1 conformity). Not edited; flagged to the user.
- GEPA results: RESULTS §15 (analyze 14483125-7).
- ~02:20 InternVL steer test finished (14483826 on ins046, 21 min for the remaining 196 units; the earlier stall was node-specific). Random directions match the learned ones → RESULTS §14h; §14g and §17 corrected.
- ~02:30 All queued work finished; no jobs left. GPU use since 2026-12-16 00:00: 51 GPU jobs, 27.75 GPU-h (sacct -X, elapsed × 1 GPU; includes the stalled 85 min on ins047 and the timed-out runs).

## 2026-12-18: paper draft
- `scripts/dev/fig_paper.py` makes the paper figures and `figures/paper/yes_rates.csv` (CPU jobs only, no GPU time). The draft itself is in the Overleaf clone, not in this repo.
- Correction: the `answer` caption was described as the text "Answer: yes" in RESULTS.md and the summary PDF. It is the photo's own sentence naming X (0 of 1,332 answer captions start with "Answer"). Wording fixed in both; numbers unchanged.
- The draft was checked statically only (citations, references, environments, table columns). It has not been compiled: no TeX on the cluster.

## 2026-12-19: round 3 of this brief (filling gaps for the paper)
Reading rules, written before any of these jobs ran:
- InternVL3-8B latecheck (single blocks, layers 14-27, val, 80 units per kind, as in section 10). A block "acts against false captions" only if
  check > 0 with a CI above 0, check_true is clearly smaller, and removing it turns a sizeable share of correct no's into yes
  (reference: about half for the Gemma components). Otherwise we report that none was found.
- GEPA for Gemma-4-E4B and InternVL3-8B: same settings, seed and test units as section 15. No re-runs with other settings.
- POPE random directions: seeds 1-10 at the norm, layer and alpha of every learned direction already reported on POPE.
  Report the rank of the learned direction among its 10 draws (false-caption yes on absent X; mean shift) together with caption-free accuracy.
  A learned direction "beats chance" only if it ranks first of 11 and its accuracy is not below the random range.
- Not started: the fresh-photo replication of the Qwen-4B layer-27 direction. All 350 photos are already used, so it needs new photos and labels.
- Jobs: late smoke 14529018 -> 14529020; GEPA InternVL smoke 14529019 -> 14529021; GEPA E4B 14529022; POPE Q4 14529023, Q8 14529024, E4B 14529025, InternVL 14529026; CPU analyses chained afterok. ins047 excluded (stalled a job on 12-16).
- 01:09 I had excluded ins047 and set long limits, so jobs waited behind ~3500 pending. Exclusion lifted, limits and memory cut on my own jobs: all started within ~20 min.
- Done: smokes 14529018/19; InternVL latecheck 14529020 (42 min); GEPA InternVL 14529021 (34 min) and E4B 14529022 (15 min); POPE Q4 14529023, Q8 14529024, E4B 14529025. RESULTS section 18a-c.
- FAILURE: InternVL POPE 14529026 TIMEOUT at 45 min on ins047. It stopped writing at 01:35 after 76 of 600 questions (second InternVL stall on that node). My 45-min limit was also too short for InternVL with 21 settings.
  Resumed as 14529237 on ins046; at ~10 s per question that would also miss its limit, so the remaining questions were split into 4 shards (14529246-9, ins047 excluded), seeded with the finished rows.
- 03:16 InternVL POPE finished from the single job 14529237 (1,200 unique rows); the backup shards were cancelled and their partial rows moved to pope/adv_rand10/unused/. Ranking: runs/pope_rank.csv. RESULTS 18c completed.
  All round 3 jobs are done. 14 GPU jobs, 6.0 GPU-h.
- 2026-12-19: at the user's request, the two Gemma-4-12B claims in ~/vlm_context/RESULTS.md (section 16) were softened with dated corrections. Original numbers kept.

## 2026-12-19 (later): closing the two coverage gaps listed in the paper
Reading rules, written before the jobs ran:
- Patching, Gemma-4-E4B and InternVL3-8B: same pairs (val + test, 905), layer step 3 and position sets (last, x, suffix) as section 5.
  The paper reports the push-set ratio (L_none < 0, shift >= 2) on TEST, as for the other three models. The analyze_patch.py layer choices (val) are reported too.
  Built-in check: patching the whole suffix at the last layer must undo about 100% of the push.
- Switch-off, Qwen3-VL-4B: single blocks, layers 18-35, val, 80 units per kind, as for the other models. Same criterion as the InternVL rule above.
- Jobs: E4B patch 14529411:14529412:14529413:14529414; InternVL patch 14529415:14529416:14529417:14529418:14529419:14529420 (ins047 excluded); Qwen-4B switch-off 14529421:14529422; analyses 14529423 14529424 14529425 14529426 14529427.
- The first analysis chain missed analyze_layers.py (it writes patch_long.csv.gz); caught before any job ran. Replaced by 14529440 14529441 14529442 (E4B) and 14529443 14529444 14529445 (InternVL).
- FAILURE: E4B patch shard 0 (14529411) TIMEOUT at 25 min after 162 of 227 pairs: I had set the limit too low for an A6000 (0.13 pairs/s). Rows kept; continuations 14529536 and 14529537. Limits of the pending shards raised to 45-50 min.
  The patching analyses now start when all 905 pairs exist (runs/r4_patch_finish.sh) instead of afterok on every shard.
- 05:49 Qwen-4B switch-off done (14529421/2, 9 min each). mlp:24 check +1.93 [1.70, 2.20], check_true +0.52, yes_made 0.00. By the rule: no Gemma-like component (no answers change), but there is one false-specific block.
- Fairness gap found: Gemma-12B's 47% is a JOINT ablation (MLP 29-35); its single blocks also have yes_made <= 0.11. Qwen-4B, Qwen-8B and InternVL only had single blocks.
  Added joint ablations for these three, fixed before running: the nine Gemma-12B groups mapped to the same relative depth (layer x n_layers/48).
  Same units and rule. A model "has Gemma-like parts" if any group has check > 0 (CI above 0), clearly smaller check_true, and yes_made of about a third or more.
  Groups, 36 layers: mlp:18-21,mlp:22-26,mlp:27-32,mlp:33-35,mlp:22-32,mlp:24-32,attn:18-21,attn:22-32,attn:33-35; 28 layers: mlp:14-16,mlp:17-20,mlp:21-25,mlp:26-27,mlp:17-25,mlp:19-25,attn:14-16,attn:17-25,attn:26-27. Jobs 14529588,14529589,14529590,14529591,14529592,14529593.
- 06:11 Groups done. Qwen-8B layers 18-21 pass the rule (RESULTS 18e): the claim "Qwen-8B has no such components" is corrected in the paper, RESULTS and the summary PDF. Qwen-4B and InternVL: none.
- E4B patching complete (905/905; RESULTS 19). analyze_patch dark vs lost for E4B, test: X tokens @18 diff -0.04 [-0.18, 0.10] (164 dark / 17 lost), no difference.
- InternVL patch shard 0 runs at 0.046 pairs/s on ins094 and will hit its limit; continuation 14529638.
- FAILURE: InternVL patch shards 1, 3, 4, 5 (14529416, 14529418, 14529419, 14529420) TIMEOUT at 45 min with 727 of 905 pairs done in total (A6000 nodes run at 0.046 pairs/s; shard 1 stopped writing at 06:11 on ins046, cause not known). Rows kept; continuations 14529817,14529818,14529819,14529820.
- 08:37 InternVL patching complete (905/905; continuations 14529817-20 all COMPLETED; analyses 14529909, 14529911, 14529912). RESULTS 20. Paper, figure and summary PDF updated.

### Closed-model test (gpt-5.6-luna), plan written before any photo was sent
- User asked for this model only. Behaviour only: the 666 items of the paper's yes-rate table, 3 cells x no caption / "There is a X.". Same system prompt and text as the open models; answers read from the text. Reasoning effort none, so the answer is immediate as in the open models.
- Report: yes rate without -> with the caption, difference with the photo bootstrap used for the other models (1,000 draws, seed 0). The caption "increases wrong answers" if the interval of the difference is above zero for borrowed or blurred.
- Second arm: hand-written instruction on the test split, share of flips fixed and correct true-caption yeses lost.
- First a trial on 10 photos for credit, format and cost. Answers that are not yes/no are counted and reported, not dropped silently.
- Trial (job 14533404): 108 questions, 0 errors, all yes/no, $0.023. User approved the full test, hard stop $3.
- Full closed-model test done: base 3,996/3,996, instr 822/822, 0 errors, $1.01. RESULTS 21. Drafted into the paper. While editing, fixed the abstract's range of the false-caption increase: 3 to 27 points over both cells (it said 23, the borrowed-only maximum).
- Hand-check labeller: the old page (slug dcbf5388) returns "not found"; republished from handcheck/ui/site as slug 41198253-36a3-4ab1-84ad-35bc885dcf91 (private, db collection "labels", starts empty).
- Hand labels received (180/280, labeller 1), all refs and label values valid. RESULTS 22; paper Limitations and a new appendix section; summary PDF rebuilt. The labeller found some items confusing; unsure answers are kept as given.

## 2026-12-24 (overnight, unsupervised): scale-up on the SAM3-verified labelled set
User request: run the experiments on the larger verified dataset; probe/answer after chain-of-thought; drop blur
images from probe training if the data allow (keep blur as an ablation); Qwen2/2.5 models if time.
Everything new lives in scale/ (scripts), data/scale/ (items, units, splits) and runs/scale/ (outputs, home disk).
Rules written before any scaled result was computed:
- Data: HF DJPAUL25/fsa-owi-caption-claims @ ba6216f (3,350 photos). vlm_context data.build_items(seed 0) on all
  records; items of the 188 SAM3-disputed segments dropped (present + its absent partner): 5,145 present, 5,145 absent.
  Images: the pool images (identical to data/images for the 350 originals; checked on 18, mean abs diff 0).
- Absent check: SAM3 text detection of the borrowed X (full phrase and head noun) on its photo;
  absent_ok <=> max top score < 0.3 (fixed before running). Calibrated against the 216 eye-checked c1 verdicts.
- Splits: 3,350 photos, random.Random(0), 60/20/20 (2,010 / 670 / 670). New splits: scaled numbers are not
  split-comparable with sections 1-24.
- Units: original photo only. present {none, asserted, answer}; absent {none, asserted}. 25,725 units.
- Probe (headline, "noblur"): caption-free train units, present (1) vs absent_ok (0); per (group, layer), lambda by
  val AUC, tau Youden on val. Groups x, last, suffix (img caption-free only). Headline = X tokens at argmax val AUC.
- Blur ablation (Qwen3-VL-4B/8B, which have the old blur units): (a) noblur on all train photos; (b) noblur on train
  photos from the original 350 only; (c) the old mixed contrast (orig/control vs blur + constructed) from the old
  runs, photos in the new train split only. All evaluated on the same new val/test units.
- Push set: absent asserted, absent_ok, L0 < 0, shift >= 2; flip set L1 > 0. Dark / lost / undecodable as in section 0.
  Report on test with 1,000-draw photo bootstrap; also all splits. Sensitivity: SAM3-verified present items only.
- CoT arm (scale/cot.py): Qwen3-VL-4B first, 8B if time. Test: all items, none + asserted; val all none; train none on
  900 seeded train photos (9,036 units). Greedy, 192 new tokens, read L after the first "Answer:". Probe at that slot
  (and mean over the reasoning), trained like the headline probe on CoT units. Report yes rates, push and flips with vs
  without CoT on the same test items, and dark/lost at the post-CoT answer slot.
- Older models: Qwen2.5-VL-7B, Qwen2-VL-7B (Qwen2.5-VL-3B if time): same extraction and noblur readout.
- Jobs: download 14622551 (Qwen2.5-VL-7B, Qwen2-VL-7B, Qwen2.5-VL-3B into runs/hf_hub); SAM3 absent check 14622556;
  extract smoke 14622558; CoT smoke 14622570.
- 02:04 CPU smoke 14622607 passed (extract 15 units, CoT 3 units; CoT ends with 'Answer:' as intended). GPU smoke jobs 14622558/14622570 cancelled (queue estimate 03:45-06:30). Real runs: E4: 14622636 14622637 14622638 C4: 14622639 14622640 14622641 14622642 E8: 14622643 14622644 14622645 Q25: 14622646 14622647 14622648 Q2: 14622649 14622650 14622651 C8: 14622652 14622653 14622654 14622655
- 02:33 FAILURE: home quota (~50 GB) hit by the Qwen2/2.5 download (14622551, 'Disk quota exceeded'); scratch takes no writes. Cancelled all pending GPU jobs and the download; deleted tonight's partial Qwen2/2.5 downloads (~10 GB). New layout: one self-contained job per model/arm (scale/model_job.sh): weights (Qwen2/2.5) and activations on the node's local disk, probes fitted on the GPU in the same job, only scores/readouts copied home. CoT activations go to home (last: all layers; reasoning mean: every 3rd layer). Jobs: M4=14623074 C4=14623075 M8=14623076 M25=14623077 M2=14623078 C8=14623079
- CoT readout CPU jobs: 14623081 (4B, after 14623074+14623075), 14623082 (8B, after 14623076+14623079).
- 03:00 SAM3 absent check 14622556 done (5,361 rows; resume job 14623083 cancelled, not needed). 4,281 of 5,145 borrowed X pass (83.2%). Calibration on the 216 eye-checked c1 items: absent 71/98 pass, ambiguous 52/85, present 8/33 (so 24% of truly present borrowed X slip through; among items that pass, 6% are eye-checked present vs 15% before filtering). Readout code tested end to end on synthetic data (job 14623088).
- 03:30 Queue: user tn2447 queued ~10 one-day GPU jobs at higher priority; my estimates moved to 11:47+ (new-job estimate 08:10). Lowered my pending GPU jobs to 4 CPUs, 24-48 GB, 2.5-3.5 h (cluster ties CPUs to memory: 128 GB had become 21 CPUs). Priority order unchanged: m4b, c4b, m8b, m25, m2, c8b.
- 04:01 Replaced the six per-model GPU jobs and two CPU readout jobs (all still pending) with 4 GPU workers ( 14624432 14624433 14624434 14624435; scale/worker.py + scale/task.sh) that claim tasks in order m4b, c4b, cr4b, m8b, m25, m2, c8b, cr8b and keep their GPU until no task is left (GPUs free up one at a time behind higher-priority jobs; one queue wait per GPU instead of per run).
- 05:14 Qwen3-4B blur ablation shows the dark share depends on probe training data (noblur all-train 0.61, noblur 350-photo subset 0.81, mixed350 0.87; test). Added a training-size control (noblur_n700/1400/2800: random train photos, seed 0) to task cr4b (CoT readout, then a 4B re-extraction on local disk; the first m4b activations were on the node's disk and are gone).
- 05:25 FAILURE (mine): editing scale/task.sh while tasks ran made bash resume at a stale offset -> 'syntax error near )' AFTER each running task's work (m4b rc=2; c4b, m8b, m25 will end the same way; m2 started after the edit). Outputs are copied inside the parsed case block, so nothing is lost: m4b checked (25,725 scores, 4 readouts) and its marker set to done by hand. cr4b/cr8b held with a lock owned by my session (14622253) so workers do not skip them on a 'failed' dependency; markers of c4b/m8b/m25 to be checked and fixed when they end. Do not edit task.sh while tasks run.
- 05:54 c4b complete (9,036 units, 86 min on A6000), rc=2 from the task.sh edit; marker set to done, cr4b released. Worker 14624432 took c8b.
- 06:04 m8b complete (25,725 units + 4 readouts, 94 min on L40S); rc=2 from the task.sh edit; marker set to done. cr4b running on 14624434 (CoT readout done, size-control extraction running).
- 06:45 m25 complete (25,725 + readout, 136 min incl. download on L40S); rc=2 from the task.sh edit, marker set to done. m2 complete rc=0 (73 min on H100). Workers 14624433 and 14624435 exited (no tasks left).
- 07:53 c8b scores complete (9,036): c8b marked done and cr8b released by watcher.
- 07:55 c8b done rc=0 (120.6 min, A6000). Race: worker 14624432 checked tasks seconds before the watcher released cr8b and exited, so cr8b runs as CPU job 14625893 (16 CPUs, probes on CPU). All GPU workers have exited.
- 08:04 cr8b (CPU job 14625893, 46 s) done. Paired CoT-vs-direct bootstrap in runs/scale/cot_paired.txt. RESULTS.md section 25 written (tables generated by scale/report.py and scale/shift_analysis.py; RESULTS.md backup before the edit: runs/scale/RESULTS.before_s25.md). All jobs finished; nothing queued. Home: 46G of ~50 GB (CoT activations ~5.8 GB in runs/scale/*/cot/).

## 2026-12-24 (afternoon, unsupervised): more models on the larger set
User request: run Gemma, InternVL and Qwen2.5-VL-3B on the larger set. Rules fixed before running (same as section 25):
- Same units (data/scale/units.jsonl, 25,725), splits, absent check, probe rules and reports as section 25.
- Models: Gemma-4-12B (eager attention, as in all earlier Gemma-12B numbers), Gemma-4-E4B (eager, as before),
  InternVL3-8B-hf (SDPA, as before; weights in runs/hf_hub), Qwen2.5-VL-3B (downloaded to the node's local disk).
- Readouts: noblur for all; for the three models with old blur-era activations also noblur350 and mixed350
  (Gemma-12B old acts on scratch dvk_outputs, E4B and InternVL in runs/<slug>/main). No CoT arm.
- Tasks g12, ge4, iv8, q25s in scale/task.sh, run by GPU workers (scale/worker.py); task.sh is not edited while they run.
- Workers: 14627281 14627282 14627283 14627284
- 14:21 Worker 14627281 (A6000, ins094) re-ran cr8b first (it had no .done marker: I ran it by hand as CPU job 14625893); GPU-fitted rerun gives identical report numbers for 8B CoT (checked). Then g12 (eager confirmed), ~7.6 units/s.
- 14:49 InternVL3-8B extracts at 1.37 units/s (~5 h; image tiling), too long for its 5 h worker 14627283: cancelled that worker 10 min in, iv8 held by my session lock until g12 extraction is home, then the 11 h worker 14627281 should take it.
- 15:13 watcher: g12 extraction copied home; iv8 lock released so worker 14627281 (11 h limit) takes it after g12.
- 16:08 g12 done (rc 0, 3 readouts), ge4 done (rc 0, 3 readouts). Worker 14627282 exited (no tasks left). Note: E4B all-train no-blur probe: caption shift 0.76 of the gap, dark share 21% vs 83% with the blur probe; the paper's 'E4B reading does not move' holds only for the small blur-trained probe.
- 17:04 q25s done (rc 0, 132 min incl. download). Worker 14627284 exited. Only iv8 left (worker 14627281).
- 21:45 iv8 done (rc 0, 366 min). All tasks done; workers exited. RESULTS.md section 26 written (backup before edit: runs/scale/RESULTS.before_s26.md); tables regenerated by scale/report.py and scale/shift_analysis.py.

## 2026-12-27 — two follow-ups (unsupervised): input order and routes; why the probe survives the caption

Written before the order runs and before the geometry of the other four models. Caveat: the full Qwen3-VL-4B geometry
smoke test had already run and been read when rule B was written, so rule B is not blind for Qwen3-VL-4B (its baseline
numbers reproduce section 24: AUC 0.967 -> 0.958, median shifts 1.74 / 0.94).

**A. Order of image, caption and question (paper appendix "Where the Object's Information Travels", Rachael's study).**
- Her code (internals/) and env are used read-only; new code in `order_routes/`. COCO photos of her fixed 400-photo
  subset re-downloaded to `data/coco/val2017/` (her copy was deleted).
- Orders ICQ (paper), IQC, CIQ, QIC, CQI. Passes: clean, full, direct (question + tail), relay (vision-end + caption
  after the image), tail only; region = her evidence tokens; all layers and heads.
- Check first: ICQ rows must reproduce her saved values (internals/results/v1/coco_core_*.parquet) to < 0.01.
- Reported: mean drop of L (clean - blocked) per order x caption, photo-bootstrap CI; the relay share
  relay / (direct + relay). Prediction stated in advance: none (exploratory).

**B. Section 7: disjoint subspaces vs partial pollution.** Paper's probe (x tokens, val-best layer), five models,
the paper's units. Caption subspace C_k = top-k PCs (plus mean) of train caption deltas. Decision rule written now:
- "disjoint" if erasing C_k (k <= 16) removes the probe's caption shift on absent items (median < 0.25 of the
  original) while same-caption AUC stays within 0.02 of the original, AND the part of w inside C_k carries no presence
  information without a caption (AUC < 0.6);
- "partial pollution" if the same erasure works but the part of w inside C_k does carry presence information without
  a caption (AUC >= 0.6) that the caption destroys (AUC with caption < 0.6);
- "entangled" if erasing C_k also removes same-caption separation (drop > 0.05).
Causal check (Qwen3-VL-4B, `subspace/subpatch.py`): patch only C_k / its complement / random 16-dim / the probe
direction from the caption-free run into the captioned run at layers 9, 15, 19, 24 (suffix positions); rescue as in
section 5.
- Jobs (2026-12-27): order smoke/parity 14767279 (ICQ parity max |diff| 0.0000); order 4B 14767288-89, 8B 14767290-91
  (8B jobs moved to any GPU and short,burst with requeue: A6000 queue estimate was the next day; 8B has no saved
  per-GPU parity target); geometry 14767281 (4B smoke), 14767285 (v1), 14767293 (v2, cancelled by me: superseded),
  14767297 (v3, final); subspace patching 14767286 (4B, 690 held-out pairs). All ended OK.
- Outcome of rule B: Qwen3-VL-4B / 8B "partial pollution"; InternVL3-8B in between (slice AUC 0.84 -> 0.66, not < 0.6);
  Gemma-4-12B / E4B fit neither category (slice informative without caption, not destroyed by it); no model "entangled".
  Gemma-4-12B's residual shift after erasure is 0.27 of the original (rule asked < 0.25). Details: FINDINGS_2026-12-27.md.
- 2026-12-27 (later): the attention-blocking order test (part A above) is DROPPED at the user's request: the user's
  question was about ordering for the PROBE, and Rachael's blocking study is not being built on. Deleted:
  `order_routes/`, `runs/order_routes/`, `data/coco/`, its job logs. RESULTS.md section 27 removed (restored from
  runs/subspace/RESULTS.before_s27.md); it will be rewritten with the Section 7 results and the probe-order test.

## 2026-12-27 (evening) — does input order change what the presence probe reads? (written before any result)

- Code `probe_order/run.py`; Qwen3-VL-4B and 8B; the paper's units and probes; false caption "There is a X.".
- Orders ICQ (paper), IQC, CIQ, QIC, CQI; caption-free references IQ (image first) and QI (image last).
- Probe positions: X tokens (the paper's) and the last position. Image-first orders use the paper's probes (val-best
  layer); image-last orders get new probes trained by the paper's rule on caption-free QI units.
- Checks: ICQ / IQ prompts and X positions must equal the paper's (asserted in the script); new ICQ probe scores are
  compared with the stored item_calls. Expected by construction (reported, not assumed): X tokens in IQC equal the
  caption-free run; X tokens in QIC and CQI cannot decode presence.
- Reported per order: same-caption AUC (present vs borrowed / blurred absent), median probe shift, fixed-threshold
  calls, d', the order's own top-8 caption subspace (share of w inside it, erasure), and the answer's yes rates.
- No directional prediction is registered.
- Jobs: smoke 14778933 (60 pairs), 4B 14778937, 8B 14778938 (after the smoke test succeeds).
- Outcome (2026-12-28, early morning): smoke 14778933, 4B 14778937 (26 min), 8B 14778938 (38 min) all COMPLETED.
  Checks: ICQ/IQ prompts and X positions asserted equal to the paper's; re-run probe scores match stored item_calls
  within bf16 noise (median |diff| 0.03-0.04 logits at X, 0.05-0.14 at last; max 0.28-0.80); X in IQC unaffected by
  the caption; X in QIC/CQI at chance (AUC 0.49-0.51). Deviation: pairs drop present items with d1 == yes (239 held-out
  present vs 262 in the geometry run); paper-order AUC still matches (0.959 vs 0.958). Results: RESULTS.md section 27b,
  FINDINGS_2026-12-27.md part B; tables with CIs from probe_order/summarise.py (runs/probe_order/summary.md).

## 2026-12-29 — gated steering runs (branch cond-steering, unsupervised)

- Worktree `~/vlm_wt/cond-steering` (main merged in: 633b46f). `runs`, `data`, `outputs` are symlinks to
  `~/vlm_context/dark_visual_knowledge/`; logs are in this worktree's `logs/`. Submitted from inside a Slurm job, not the
  login node (the cluster kills agents there). Instructions followed: GATED_STEERING.md. No script was changed.
- Stage 0 (jobs 14811375-78): GATE_STAGE0 OK for Qwen3-VL-8B, Gemma-4-E4B, Qwen3-VL-4B, InternVL3-8B (the fixed-steering
  numbers of RESULTS 11/14 reproduce). Verdict in all four: hard and soft gate "beat neither" fixed steering nor the
  offset baseline on test (95% CI includes 0 or is below 0). Largest possible gain of any gate: 0.098 / 0.136 / 0.248 / 0.157.
- Model runs: Qwen3-VL-8B chain submitted 05:31 (learn 14811395, check 14811396, val 14811397-98, select 14811399,
  test 14811400, pope 14811402, fresh 14811404-06, analyze 14811401/03/07). Job ids: runs/gated_jobids.txt.
  Gemma-4-E4B is submitted after the 8B check job is OK. GPU queue estimates were 8+ hours at submission.

### 2026-12-29 07:10: other models queued behind the check jobs

- The session's allocation ends about 16:00, before the Qwen3-VL-8B check job is expected to run. So the other chains were submitted now with a dependency added by `scontrol update` (scripts not edited). The check stage exits non-zero on failure, so `afterok` enforces the rule "Gemma only after the 8B check is OK".
  - Gemma-4-E4B: learn 14811766 waits for the 8B check 14811396; check 14811767, val 14811768/69, select 14811770, test 14811771, pope 14811773, fresh 14811775-77, analyze 14811772/74/78.
  - Optional models, both waiting for the Gemma check 14811767: Qwen3-VL-4B learn 14811780 ... analyze fresh 14811792; InternVL3-8B learn 14811793 ... analyze fresh 14811805.
- If a check fails, everything behind it stays pending (DependencyNeverSatisfied) or is killed; read the check log before doing anything else.
- All job ids: `runs/gated_jobids.txt`.
- 08:37: Qwen3-VL-8B learn 14811395 COMPLETED in 16 min 39 s: `GATE_LEARN OK qwen3-vl-8b-instruct 216 classifiers`. Check 14811396 running.
- 10:57: Qwen3-VL-8B check 14811396 OK (8 units), val shards OK (202 + 201 units; 39 and 42 min), select OK: 23 configs frozen, main arm probe_hard = push:18:3 gated by the X-token probe at layer 18 (tau 2.64), mean gate 0.77 on val. Test, POPE and fresh jobs are pending; the scheduler estimates starts between 01:25 and 10:25 on 2026-12-30. Gemma-4-E4B learn 14811766 is released (estimate 01:25 on 2026-12-30).
- 14:55: session moved to a new Slurm allocation (14815115, ends about 03:05 on 2026-12-30). Queued jobs were not touched.
- 15:45: Qwen3-VL-8B test 14811400 OK (715 units, 53 min) and analyze-test 14811401 OK. **Verdict: main is not shown to be better than fixed steering.** Test: 441 units, 70 photos, 39 flipped answers, 131 correct yes answers. Net (fix - broken): fixed 0.804 [0.68, 0.91]; main = probe_hard 0.814 [0.73, 0.90]; probe_soft 0.813; offset 0.739; veto 0.653; combo 0.799; ungated main 0.779. Differences in net: main - fixed +0.010 [-0.094, +0.126]; main - offset +0.075 [-0.072, +0.242]; main - veto +0.161 [+0.034, +0.289]; main - ungated +0.035 [-0.029, +0.095]. Files: `runs/qwen3-vl-8b-instruct/steer_gated/results/test_{methods.csv,summary.json,units.csv}`.
- Gemma-4-E4B learn OK (252 classifiers) and check OK (8 units). Qwen3-VL-4B learn OK (216 classifiers) and check OK. InternVL3-8B learn running; Qwen3-VL-8B POPE running.
- 15:55: Qwen3-VL-8B POPE 14811402 OK (600 units, 11 min) and analyze-pope 14811403 OK. **Verdict: main is not shown to be better than fixed steering.** POPE: 600 units, 368 photos, 18 flipped answers, 266 correct yes answers. Net: fixed 0.861 [0.82, 0.90]; main = probe_hard 0.842 [0.80, 0.88]; probe_soft 0.891 [0.86, 0.93]; offset 0.861; caption edit (cap_fixed, cap_2pass) 0.940 [0.91, 0.97]; veto 0.320; combo 0.504. Differences: main - fixed -0.019 [-0.043, +0.004]; main - offset -0.019 [-0.046, +0.008]; probe_soft - fixed +0.030 [+0.011, +0.052]; probe_soft - offset +0.030 [+0.010, +0.056]. The soft gate was not the pre-chosen main arm, and only 18 flipped answers exist here.
- fresh0 14811404 running.
- 16:21: **InternVL3-8B (optional) check 14811794 FAILED**: `STEER_GATED FAILED internvl3-8b-hf: gated rows do not match their ungated rows`. Learn 14811793 had finished (39 min). In the check log the arm `cap-suffix:0:0@shut` (caption edit with the gate shut, which must equal `base`) differs from base in every unit, by up to 0.84 (limit 0.3); `push:15:2@shut`, `cap-suffix:16:0@shut` and `cap-suffix:0:1` equal base exactly. The other printed checks look normal (steering moves L by 2.06, blocked attention 0, saved-run agreement within 1). Per GATED_STEERING.md: stopped for this model, nothing resubmitted, no script edited. Log to send: `logs/gated-internvl3-8b-hf-check-14811794.out`. The jobs behind it were cancelled by Slurm (dependency never satisfied).
- 17:35: at the user's request, lowered the time limit to 01:30:00 on the 15 pending gated GPU jobs (`scontrol update TimeLimit`; no script edited). Measured on Qwen3-VL-8B: val shards 39-42 min, test 53, POPE 11, fresh shards 45. If a job hits the limit (TIMEOUT), resubmit that stage by name: finished units are skipped. Qwen3-VL-8B fresh.s0 and fresh.s1 OK (1745 and 1744 units).
- 18:26: Qwen3-VL-8B fresh.s2 OK and analyze-fresh 14811407 OK: verdict again 'main is not shown to be better than fixed steering' (5233 units, 2614 photos; main - fixed +0.011 [-0.025, +0.043]). Qwen3-VL-8B is complete; written to RESULTS.md section 28. Gemma-4-E4B and Qwen3-VL-4B val shards started 18:12.

- 2026-12-29 20:32. Gemma-4-E4B: val shards OK (202 + 201 units, 18 min each), select OK (22 configs frozen). Qwen3-VL-4B: val shards OK (202 + 201 units, 32 and 34 min), select OK (22 configs frozen). Test, POPE and fresh jobs for both are pending. No failures.

- 2026-12-29 23:43. Gemma-4-E4B: test OK (14811771, 715 units, 19 min), analyze-test OK (14811772). Main arm push:21:2@probe_hard. Test (441 units, 70 photos, 67 flips, 132 true yes): fixed net 0.707 [0.58, 0.82]; main 0.707, identical to fixed and to main_ungated in every column (main - fixed +0.000 [+0.000, +0.000]); offset 0.736; veto 0.654; agree_gate 0.781; cap_fixed 0.781. Verdict: main is not shown to be better than fixed steering. POPE (14811773) running.

- 2026-12-29 23:58. Gemma-4-E4B: POPE OK (14811773, 16 min), analyze-pope OK (14811774). POPE (600 units, 368 photos, 31 flips, 263 true yes): fixed net 0.835 [0.75, 0.90]; main 0.835, again identical to fixed and main_ungated (+0.000 [+0.000, +0.000]); soft 0.776; offset 0.770; veto 0.375; combo 0.538; cap_fixed 0.818. main - offset +0.065 [+0.036, +0.095]; main - veto +0.460 [+0.323, +0.611]. Verdict: main is not shown to be better than fixed steering (it is above the offset). fresh0 (14811775) running.

## 2026-12-29 — push-back components (branch pushback-circuit, unsupervised)

- Worktree `~/vlm_wt/pushback-circuit` (main merged in: 661ac20). `runs`, `data`, `outputs` are symlinks to
  `~/vlm_context/dark_visual_knowledge/`; logs are in this worktree's `logs/`. Submitted from inside a Slurm job.
  Instructions followed: PUSHBACK.md. No script was changed.
- Smoke jobs submitted 05:28 for all five models: Qwen3-VL-8B 14811379, Gemma-4-12B 14811380, Gemma-4-E4B 14811381,
  Qwen3-VL-4B 14811382, InternVL3-8B 14811383 (job ids: runs/pushback_jobids.txt). A model's full run is submitted only
  after its smoke job prints PUSHBACK_SMOKE OK. GPU queue estimates were 8+ hours at submission.

### 2026-12-29 07:10: Qwen3-VL-8B smoke passed; all full runs queued

- Smoke 14811379 COMPLETED in 30 min 39 s: `PUSHBACK_SMOKE OK qwen3-vl-8b-instruct: all stages ran`. Smoke numbers have no meaning (9 cases, all parts pass the gate by design).
- Smoke speeds on Qwen3-VL-8B (cases/s, first batch only, so rough): check 0.10, ablate 0.13, swap 0.08, blocks 0.02, heads 0.009, final 0.04-0.05.
- Full run Qwen3-VL-8B: means 14811708, check 14811709, ablate 14811710/11, gate 14811712, attr 14811713, swap 14811714, blocks 14811715, heads 14811716, final 14811717, report 14811718.
- The session's allocation ends about 16:00, before the later smoke jobs run. So the other four full runs were submitted now, and each `means` job was given `afterok:<that model's smoke job>` with `scontrol update`. The smoke script exits non-zero when a stage fails, so a full run starts only after its smoke passed. Scripts were not edited.
  - Gemma-4-12B: means 14811722 (waits for smoke 14811380) ... report 14811732.
  - Gemma-4-E4B: means 14811733 (smoke 14811381) ... report 14811743.
  - Qwen3-VL-4B: means 14811744 (smoke 14811382) ... report 14811754.
  - InternVL3-8B: means 14811755 (smoke 14811383) ... report 14811765.
- Compare job 14811779 waits (afterok) for all five report jobs. If one model fails, it never starts: rerun the failed stages, then submit compare again.
- If a smoke fails, its `means` job stays pending with DependencyNeverSatisfied; cancel that model's chain after reading the smoke log.
- All job ids: `runs/pushback_jobids.txt`.
- 07:01: Gemma-4-12B smoke 14811380 COMPLETED in 6 min 42 s: `PUSHBACK_SMOKE OK gemma-4-12b-it: all stages ran`. Its full run is released.
- 08:37: all five smoke jobs COMPLETED with `PUSHBACK_SMOKE OK` (Gemma-4-E4B 13 min 42 s, Qwen3-VL-4B 13 min 38 s, InternVL3-8B 34 min 17 s). Full runs: means and check OK for Qwen3-VL-8B and Gemma-4-12B; means OK for Gemma-4-E4B.
- 10:57: Qwen3-VL-8B ablate-val OK (50 min 39 s); ablate-test pending (estimate 13:21). Gemma-4-12B ablate jobs estimated 18:25 and 19:20; Qwen3-VL-4B and InternVL3-8B means estimated 00:25 on 2026-12-30. No failed job so far.
- 13:47: Qwen3-VL-8B ablate-test OK (411 cases, 3 parts; 22 min 46 s) and gate OK: **passed none of ['mlp:18-21', 'attn:18-21']**. PUSHBACK.md says this is a result, not an error; the later stages (attr, swap, blocks, heads, final, report: 14811713-18) are left queued and should end at once with OK.
  - Gate table (log `logs/pushback-qwen3-vl-8b-instruct-gate-14811712.out`), column `check` on test, n = 274: mlp:18-21 zero +1.99 [1.64, 2.38], mean -0.38 [-0.65, -0.08], twin -0.08 [-0.41, 0.29]; attn:18-21 zero +1.28 [0.92, 1.67], mean -1.82 [-2.13, -1.51], twin -2.75 [-3.08, -2.41]. Val shows the same signs. Only the zero replacement gives a check above 0; mean and twin replacement do not.
- Gemma-4-12B ablate-val started 13:45.
- This session's allocation ends about 16:00. To continue: read the OK/FAILED lines, wait for the five report jobs and compare job 14811779, then write RESULTS.md and commit to `pushback-circuit`.
- 14:03: Gemma-4-12B ablate val (375 cases) and test (411 cases) OK; gate OK: **passed ['mlp:29-35'] of ['mlp:29-35']**. Its attr/swap and blocks/heads/final stages are released. Gemma-4-E4B check OK (12 cases). Qwen3-VL-4B means running.
- 18:26: Qwen3-VL-8B attr and blocks ended at once (7 s each, no part passed the gate). Gemma-4-12B attr started 18:23.

- 2026-12-29 20:32. Gemma-4-12B: attr OK (job 14811727, 4 min, mlp:29-35), blocks OK (14811729, 7 min). Gemma-4-E4B: ablate val OK (375 cases, 12 min), ablate test OK (411 cases, 13 min), gate OK (14811737): passed none of ['attn:24', 'attn:29', 'mlp:25-31']. Qwen3-VL-4B ablate val (14811746) running. No failures.

- 2026-12-29 21:22. Qwen3-VL-4B: ablate val OK (14811746, 22 min), ablate test OK (14811747, 23 min), gate OK (14811748): passed ['mlp:24'] of ['mlp:24']. Test check for mlp:24 (n=274): zero +1.96 [1.82, 2.09], mean +0.54 [0.43, 0.65], twin +0.05 [-0.07, 0.16]. InternVL3-8B ablate val (14811757) running. 19 jobs wait on priority, 26 on dependencies. No failures.

- 2026-12-29 23:12. InternVL3-8B: ablate val OK (14811757, 54 min), ablate test OK (14811758, 59 min), gate OK (14811759): passed ['attn:17'] of ['attn:17']. Test check for attn:17 (n=274): zero +0.50 [0.40, 0.61], mean +0.50 [0.42, 0.58], twin +0.33 [0.26, 0.41]. All five gates done: passed in Gemma-4-12B (mlp:29-35), Qwen3-VL-4B (mlp:24), InternVL3-8B (attn:17); none in Qwen3-VL-8B, Gemma-4-E4B. Qwen3-VL-8B swap and heads ended at once as expected. Gemma-4-12B swap (14811728) running. No failures.

- 2026-12-29 23:43. Gemma-4-12B swap OK (14811728, 8 min, mlp:29-35). No failures.

- 2026-12-30 00:08. Paused monitoring at the user's request (new Slurm allocation). Watcher stopped; queued jobs left running. 66 of 102 jobs finished, 1 running (gated Gemma-4-E4B fresh0 14811775), 35 pending.

- 2026-12-30 00:16. Monitoring resumed in allocation 14822311 (ends about 12:10 on 2026-12-30). Gemma-4-E4B gated fresh0 OK (14811775, 20 min); fresh1 running. No new failures.

- 2026-12-30 01:02. Gemma-4-E4B: fresh shards OK (14811775-77, 20 min each), analyze-fresh OK (14811778). Fresh (5233 units, 2614 photos, 881 flips, 1413 true yes): fixed = main net 0.684 [0.65, 0.71]; offset 0.662; veto 0.608; pres_gate 0.707. Gate open on 100% of flips and 95.1% of true yes. Verdict: main is not shown to be better than fixed steering (it is above the offset). Wrote RESULTS.md section 28d. Qwen3-VL-4B test (14811785) running.

- 2026-12-30 01:47. Qwen3-VL-4B: test OK (14811785, 42 min), analyze-test OK (14811786). Main arm push:21:3@probe_hard. Test (441 units, 70 photos, 45 flips, 129 true yes): fixed net 0.755 [0.63, 0.86]; main 0.711 [0.58, 0.83]; soft 0.683; pres_gate 0.725; offset 0.733; veto 0.627; combo 0.703; ungated main 0.717; cap_fixed 0.838; cap_2pass 0.846. main - fixed -0.044 [-0.131, +0.025]; main - offset -0.022 [-0.084, +0.018]; main - veto +0.083 [-0.027, +0.211]; main - ungated -0.007 [-0.070, +0.035]. Gate open on 97.8% of flips, 40.3% of true yes. No-caption yes lost (n=113): fixed 0.354, main 0.301, ungated 0.389. Verdict: main is not shown to be better than fixed steering. POPE (14811787) and fresh shards (14811789-91) running together.

- 2026-12-30 02:32. Qwen3-VL-4B: POPE OK (14811787, 17 min), analyze-pope OK (14811788). POPE (600 units, 368 photos, only 8 flips, 253 true yes): fixed net 0.913 [0.87, 0.95]; main 0.808 [0.53, 0.95]; soft 0.846; offset 0.913; veto 0.518; combo 0.802; cap_fixed = cap_2pass 0.972 [0.95, 0.99]. main - fixed -0.105 [-0.379, +0.034]; main - veto +0.290 [+0.014, +0.466]; soft - fixed -0.067 [-0.105, -0.031]; cap_fixed - fixed +0.059 [+0.031, +0.092]. Gate open on 100% of flips, 77.5% of true yes. Verdict: main is not shown to be better than fixed steering. fresh2 OK (32 min); fresh0 and fresh1 still running at 54 and 51 min (limit 1 h 30 min).

- 2026-12-30 03:08. Qwen3-VL-4B: fresh0 and fresh1 OK (80 and 82 min, inside the 90 min limit), analyze-fresh OK (14811792). Fresh (5233 units, 262 flips, 1354 true yes): fixed 0.697, main 0.736, soft 0.770, offset 0.696, veto 0.669, combo 0.762; main - fixed +0.038 [+0.002, +0.073]; main - combo -0.026 [-0.075, +0.022]. Verdict: main is above fixed steering and above the offset, but not shown to be better than combo. All gated-steering jobs are now finished (InternVL excluded). Wrote RESULTS.md sections 28e and 28f.

- 2026-12-30 01:02. Gemma-4-12B heads OK (14811730, 3 min). No failures.

- 2026-12-30 02:32. Qwen3-VL-8B final and report OK (14811717-18, nothing to do: no part passed). Gemma-4-E4B attr and blocks OK (nothing to do). Qwen3-VL-4B attr OK (14811749, 10 min), blocks OK (14811751, 15 min). InternVL3-8B attr (14811760) running. No failures.

- 2026-12-30 03:09. Gemma-4-12B: final OK (14811731, 14 min), report OK (14811732): verdict mlp:29-35 CIRCUIT (top 5% recover 8.68, random at most -1.06, edges that pass: image<-caption, caption<-caption, caption<-image). InternVL3-8B attr OK (14811760, 20 min); blocks (14811762) running. No failures.

- 2026-12-30 06:08. Gemma-4-E4B: swap, heads, final OK (nothing to do), report OK (14811743): no part passed the gate. Qwen3-VL-4B: swap OK (23 min), heads OK (19 min), final OK (40 min), report OK (14811754): verdict mlp:24 NOT CONFIRMED: the check of the caption response is not above 0 on test. InternVL3-8B: blocks OK (36 min), swap OK (72 min); heads (14811763) running; final, report and compare pending. No failures.

- 2026-12-30 07:45. InternVL3-8B: heads OK (56 min), final OK (61 min), report OK (14811765): attn:17 ATTENTION PART (the neuron rule does not apply). Compare 14811779 FAILED: OSError loading the InternVL config offline (its files are in runs/hf_hub, the job used the main cache). Rerun as 14827705 with HF_HUB_CACHE=logs/hf_merged (links to both caches): OK, 5 models, runs/pushback_compare.csv. No script edited. All push-back jobs finished. Wrote RESULTS.md section 29.
