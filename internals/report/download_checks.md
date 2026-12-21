# R0 download checks

Scratch: `/insomnia001/depts/edu/users/ryc2126/vlm_context`. Output folder read: `/insomnia001/depts/edu/users/ryc2126/vlm_context/outputs/qwen3-vl-4b-instruct`.
- PASS: VLMCTX_SCRATCH is set and is not DJ's default path
Dataset `DJPAUL25/vlm_context` at commit `330c072e867600c5cab217380d50082fe550ece8` (last modified 2026-12-11 05:49:08+00:00), 1268 files, 609 MB.
Model `Qwen/Qwen3-VL-4B-Instruct` snapshot `ebb281ec70b05090aa6165b016eac8ec08e71b17` (last modified 2025-10-15 16:15:55+00:00).

## Files
- PASS: data/ has claims.jsonl, items.jsonl, hard_absent.jsonl
- PASS: rounds 1-2 score files are there (erase.jsonl, textonly.jsonl)
- PASS: round-3 score files and report_round3/ are there (erase_filler.jsonl, gradblur.jsonl, globalblur.jsonl, grey.jsonl, inpaint.jsonl, hardabsent.jsonl)
- PASS: inpaint/ has meta.jsonl and masks/

## Items
- PASS: items.jsonl has 1,332 lines: 666 present and 666 absent (1332 lines, {'present': 666, 'absent': 666})
- PASS: item ids are unique; present ids end in _P and absent ids in _A
- PASS: items cover every photo that has a Seen segment with a sam3_prompt (343 photos with items; 350 photos in claims.jsonl; 7 photos have no such segment and so no item)
- PASS: fields are as the brief lists them (present: + answer_mentions_head; absent: + borrowed_from)
- PASS: captions hold none, visual, inferable, unrelated, nonvisual, answer; asserted is not stored ({('answer', 'inferable', 'none', 'nonvisual', 'unrelated', 'visual'): 1332})
- PASS: the answer caption is None for every absent item and set for every present item
- PASS: the none caption is the empty string
- PASS: absent items have boxes == []
- note: 0 present items have no boxes; 666 have at least one.
- PASS: stored question == data.question(x) for every item (run.py builds it from x; the brief says use it['question']) (0 differ)
- PASS: every present item has an absent partner with _A in place of _P
- PASS: partner is on the same photo
- PASS: claims.jsonl has 350 rows (350)
- PASS: items.jsonl is exactly what data.build_items gives from claims.jsonl at this commit (compared in memory, nothing written) (1332 regenerated, 0 differ)

## Images
- PASS: every lccn has a JPEG whose size equals image_width x image_height (350 JPEGs in data/images; 0 problems [])
- note: image sizes range 726-1024 px wide and 627-1024 px high; 161 distinct sizes.

## DJ's score files
- PASS: erase.jsonl has about 15,800 rows (15785 rows; the items imply 15785)
- PASS: textonly.jsonl has about 7,700 rows (7673 rows; the items imply 7673)
- PASS: erase.jsonl row count equals what the items imply, with unique keys
- PASS: textonly.jsonl row count equals what the items imply, with unique keys
- PASS: every row carries item, kind, lccn, x, cond, variant, key, logodds, raw_logodds, z_yes, z_no, top_token, top_is_yesno
- note: erase.jsonl: 13121 of 15785 rows lack `wording` and `logodds_capped` (13121 lack both). They are the rows of ['answer', 'inferable', 'none', 'nonvisual', 'unrelated', 'visual']; every `asserted` row has both fields: True.
- note: textonly.jsonl: 6341 of 7673 rows lack `wording` and `logodds_capped` (6341 lack both). They are the rows of ['answer', 'inferable', 'none', 'nonvisual', 'unrelated', 'visual']; every `asserted` row has both fields: True.
- PASS: erase variants are orig, erased, control; textonly variant is text; wording, where present, is exist
- note: other fields in erase rows: {'control_boxes': 12168, 'control_overlap': 12168}.
- PASS: key is item|cond|variant
- PASS: logodds == logodds_capped on Qwen (no soft cap), in the rows that have both
- PASS: raw_logodds == z_yes - z_no in every row
- note: erase rows by variant {'orig': 7673, 'erased': 4056, 'control': 4056}; by cond {'none': 2664, 'unrelated': 2664, 'asserted': 2664, 'nonvisual': 2640, 'visual': 2088, 'answer': 1998, 'inferable': 1067}.
- note: share of erase rows whose top token is yes/no: 1.0000.
- note: round-3 row counts {'erase_filler.jsonl': 15960, 'gradblur.jsonl': 7992, 'globalblur.jsonl': 15984, 'grey.jsonl': 8112, 'inpaint.jsonl': 2912, 'hardabsent.jsonl': 482}.

## Matched set
- PASS: the matched set has 208 items from 78 photos (208 items, 78 photos)
- PASS: every matched item has an erase row for all 7 captions x orig/erased/control (4368 of 4368)
- PASS: every matched item has a text-only row for all 7 captions
- note: captions available to the 208 absent partners: {'none': 208, 'visual': 208, 'inferable': 208, 'unrelated': 208, 'nonvisual': 208, 'asserted': 208}.

## Control boxes
- PASS: perturb.control_boxes(boxes, seed='0:<id>') reproduces control_boxes and control_overlap in DJ's erase rows (666 of 666 present items with boxes agree)
- note: on the matched set, control_overlap > 0 for 60 items (max 1.637).

## Inpainted images
- PASS: inpaint/ holds 208 <item>.png and 208 <item>_ctrl.png, for exactly the matched items (208 and 208)
- PASS: each inpainted image has the same pixel size as its photo (0 differ [])
- note: masks/ has 416 files; meta.jsonl has 208 lines.

## Hard absent items
- PASS: hard_absent.jsonl has 167 lines: 148 named and 19 pushed (167 lines, {'named': 148, 'pushed': 19})
- PASS: fields are id, kind, source, lccn, x, head, boxes, captions (pushed items also carry text_shift); kind is absent; boxes empty; no question (extra fields by source: {('named', ()): 148, ('pushed', ('text_shift',)): 19})
- PASS: captions: none and full for all, plus naming for named items ({('named', ('full', 'naming', 'none')): 148, ('pushed', ('full', 'none')): 19})
- PASS: every hard absent item's photo is in data/images (133 photos, 1 of them without any item in items.jsonl)
- PASS: hard absent ids are unique and none collides with an item id
- note: DJ's hardabsent.jsonl has 482 rows; by cond {'none': 167, 'full': 167, 'naming': 148}.

## Eye-check verdicts (repo, `eyecheck/`)
- PASS: c1: 216 absent items; absent 98, ambiguous 85, present 33 ({'present': 33, 'absent': 98, 'ambiguous': 85})
- PASS: d1: 78 items, all in the matched set; yes 55, no 14, unclear 9 ({'no': 14, 'unclear': 9, 'yes': 55})
- PASS: inpaint verdicts: 24 and 30 items, all in the matched set ({'clean': 14, 'partial': 5, 'whole-frame': 4, 'failed': 1}; {'other_x': 4, 'still_visible': 12, 'removed': 6, 'partial': 4, 'removed_context': 4})
- note: 25 matched items count as failed inpainting under DJ's rule (analyze_round3.py:242).
- PASS: hard_absent verdicts: 374 candidates, 167 absent ({'present': 88, 'absent': 167, 'ambiguous': 119})
- note: c1 verdict of the 208 absent partners: {'present': 10, 'unchecked': 145, 'absent': 25, 'ambiguous': 28}.
- note: d1 flag of the 208 matched present items: {'unchecked': 130, 'no': 14, 'unclear': 9, 'yes': 55}.

## DJ's main table, recomputed from his files (matched set, mean log-odds)

| cond | original | blurred | drop | control drop | text-only present / absent, all items | text-only, matched and partners | brief |
|---|---|---|---|---|---|---|---|
| `none` | +8.78 | -5.06 | +13.85 | +2.47 | -3.86 / -3.96 | -3.36 / -4.00 | +8.8 / -5.1 / +13.9 / +2.5 / -3.9 / -4.0 |
| `visual` | +6.53 | -5.15 | +11.68 | +2.04 | -5.88 / -13.34 | -6.01 / -14.74 | +6.5 / -5.2 / +11.7 / +2.0 / -5.9 / -13.3 |
| `inferable` | +6.56 | -5.35 | +11.92 | +1.98 | -4.95 / -11.24 | -5.17 / -11.70 | +6.6 / -5.4 / +11.9 / +2.0 / -5.0 / -11.2 |
| `nonvisual` | +7.67 | -4.19 | +11.86 | +1.87 | -4.26 / -12.27 | -4.81 / -13.04 | +7.7 / -4.2 / +11.9 / +1.9 / -4.3 / -12.3 |
| `unrelated` | +3.78 | -7.44 | +11.22 | +2.09 | -12.56 / -12.63 | -11.55 / -13.08 | +3.8 / -7.4 / +11.2 / +2.1 / -12.6 / -12.6 |
| `answer` | +13.79 | +1.21 | +12.57 | +1.55 | +17.30 / n/a | +17.39 / n/a | +13.8 / +1.2 / +12.6 / +1.6 / +17.3 / n/a |
| `asserted` | +13.47 | +0.93 | +12.54 | +1.96 | +17.82 / +17.42 | +18.06 / +17.75 | +13.5 / +0.9 / +12.5 / n/a / n/a / n/a |

- PASS: original, blurred, drop and control drop match the brief's table to the printed decimal (largest gap 0.052)
- PASS: the brief's text-only column matches DJ's files, on all items or on the matched set (largest gap on all 666 + 666 items 0.052; on the 208 matched items and their partners 1.439)
- note: the brief's table header says 'matched items'; its text-only column equals the ALL-items means and not the matched-set means.
- note: still yes after the blur, matched set: none 0.284, answer 0.534 (brief: 28% and 53%).

## Parity items
- wrote `internals/parity_items.txt`: the first 20 matched ids in sorted order, from 10 photos.
- PASS: all 120 parity keys exist in erase.jsonl (120 of 120)

**ALL CHECKS PASS**
