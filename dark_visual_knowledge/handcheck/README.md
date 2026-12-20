# Hand-check sheet (A5)

280 items in five tasks. Each task re-checks a model-made label that the study relies on:

| task | n | what the labeller decides | where the current label came from |
|---|---|---|---|
| hard_absent | 90 | is X absent / present / ambiguous in the photo? (natural "hard absent" items) | vlm_context hard-absent verdicts |
| c1 | 50 | is the borrowed X present / absent / ambiguous in this photo? (constructed items) | vlm_context c1 verdicts |
| d1 | 40 | outside the red boxes, is there another X (yes / no / unclear)? If yes, erasing the boxes does not make X absent | vlm_context d1 verdicts |
| inpaint | 40 | is the inpainted object clean / removed / still visible / partial / failed / whole-frame / ...? | inpaint_verdicts.tsv, inpaint_yes_verdicts.tsv |
| span_tier | 60 | is the caption phrase seen / inferable / non_visual / misc? | vlm_context span tiers |

Items are stratified by the current label (counts are printed by `scripts/build_handcheck.py`, seed 0).

## Files

- `handcheck_sheet_blind.tsv`: **give this one to labellers.** It has no `current_label` column. Fill
  in `human_1` (and `human_2` for a second labeller) using exactly one value from `labels`. Use
  `notes` for anything odd.
- `handcheck_sheet.tsv`: the same rows, with `current_label`. Don't show it to labellers.
- Images are in `/insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs/handcheck_images/`. Boxes are
  drawn in red where the task concerns a region. `image2` (inpaint rows only) is the image after removal.

## Scoring

```
python scripts/kappa.py handcheck/handcheck_sheet.tsv --blind-file <filled_blind.tsv>
```

This reports Cohen's κ with photo-clustered bootstrap 95% CIs for current vs human_1, current vs
human_2 and human_1 vs human_2, per task. It gives the full label set and the collapsed binary
decision the study actually uses (e.g. absent vs not absent). Blank cells are skipped pairwise.

Labels from one person (180 of 280 items): `human/handcheck_filled_2026-12-19.tsv`. Results: RESULTS.md section 22.
