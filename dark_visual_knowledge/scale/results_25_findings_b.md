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
