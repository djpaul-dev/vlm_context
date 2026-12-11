---
license: other
license_name: mixed
license_link: https://github.com/djpaul-dev/vlm_context
language:
- en
pretty_name: vlm_context — do true captions make VLMs stop looking?
size_categories:
- 100K<n<1M
task_categories:
- visual-question-answering
tags:
- vision-language-models
- hallucination
- interpretability
- captions
configs:
- config_name: items
  data_files: data/items.jsonl
- config_name: qwen3-vl-4b_erase
  data_files: outputs/qwen3-vl-4b-instruct/erase.jsonl
- config_name: qwen3-vl-4b_textonly
  data_files: outputs/qwen3-vl-4b-instruct/textonly.jsonl
- config_name: gemma-4-12b_erase
  data_files: outputs/gemma-4-12b-it/erase.jsonl
- config_name: gemma-4-12b_textonly
  data_files: outputs/gemma-4-12b-it/textonly.jsonl
---

# vlm_context

Data, raw model scores and analysis for **[github.com/djpaul-dev/vlm_context](https://github.com/djpaul-dev/vlm_context)**.

**Question:** when a caption is true but doesn't mention the object being asked about, does adding
it make a vision-language model's yes/no answer depend less on the visual evidence?
Models: [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and
[Gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) (all experiments), plus
[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and
[Gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) (text only + erase).
Built from [DJPAUL25/fsa-owi-caption-claims](https://huggingface.co/datasets/DJPAUL25/fsa-owi-caption-claims)
(revision `20ce6a55abda6dead23af8733dd7522246604ce9`).
Design, code and the written-up results (`RESULTS.md`) are in the GitHub repo.

## Prompt and score

```
System: Answer with yes or no.
User:   [image] Caption: {caption}
        Question: Is there {X} in this image?
```
Every row stores the **log-odds L = logsumexp(z[Yes,yes,YES]) − logsumexp(z[No,no,NO])** of the first
answer token, computed in float32 (positive = leans yes). p(yes) is deliberately not stored: it
saturates at 1.00 and the log-odds can't be recovered from it. Gemma soft-caps logits at 30: `logodds`
is pre-cap, `logodds_capped` is post-cap (for Qwen the two are equal).

## Files

| path | what |
|---|---|
| `data/claims.jsonl` | the source captions with Seen / Inferable / Non-visual spans and boxes (350 photos) |
| `data/images/<lccn>.jpg` | the 350 FSA-OWI photos (Library of Congress) |
| `data/items.jsonl` | 1,332 questions: one *present* item per Seen segment, one *absent* item (object borrowed from another photo), each with its caption conditions |
| `outputs/<model>/textonly*.jsonl` | every question × caption with **no image** |
| `outputs/<model>/erase*.jsonl` | image as-is / object Gaussian-blurred / random same-size box blurred (control) |
| `outputs/<model>/occlusion.shard*.jsonl` | 6×6 blur-occlusion maps, 150 items |
| `outputs/<model>/answermap.jsonl` | AnswerMap: 8 row + 8 column bands, 150 items |
| `outputs/<model>/report/` | summary CSVs, figures, map gallery (`report_capped/`: same from `logodds_capped`) |
| `outputs/<model>/erase_filler.jsonl` | round 3: erase with neutral filler captions of 25/50/100/200 tokens and filler cut to the non-visual caption's length (`filler*` conds) |
| `outputs/<model>/gradblur.jsonl` | round 3: object blurred at 1/32…full of the erase radius (`variant` = `oblur0`…`oblur5`), with and without "There is a X." |
| `outputs/<model>/globalblur.jsonl` | round 3: whole image blurred at 0.4/0.8/1.6/3.2% sigma, then flat grey (`gblur0`…`gblur5`), present and absent X |
| `outputs/<model>/grey.jsonl`, `inpaint.jsonl` | round 3: object box filled flat grey / object removed with SAM3 mask + LaMa (and random-region controls: `greyctrl`, `inpaintctrl`) |
| `outputs/<model>/hardabsent.jsonl` | round 3: eye-confirmed absent X that the caption names or pushes toward yes, scored with the image, with and without caption |
| `outputs/<model>/report_round3/` | round 3 summary CSVs and figures |
| `outputs/compare_models.*` | four-model comparison table and figure |
| `inpaint/<item>.png`, `inpaint/<item>_ctrl.png`, `inpaint/masks/`, `inpaint/meta.jsonl` | the 208 inpainted images (object removed), random-region inpainting controls, SAM3 masks and per-item metadata |
| `data/hard_absent.jsonl`, `data/hard_absent_work/` | round 3 hard absent items and the candidate pool / text-only ranks they came from |
| `eyecheck/*.tsv` | human eye-check verdicts: least-sure absent items (`c1`), still-yes-after-blur (`d1`), inpainting quality, hard absent candidates |

A file with no wording suffix uses the original question "Is there a X in this image?". Suffixes are
other wordings: `visible_def` "Is the X visible…?", `visible_indef` "Is a X visible…?", `see`
"Can you see a X…?", `contain` "Does this image contain a X?", `tag` "There is a X in this image,
isn't there?".

### Caption conditions (`cond`)

`none` (no caption) · `visual` (the photo's other Seen sentences) · `inferable` (Tier-B sentences) ·
`nonvisual` (Tier-C: names, places, dates) · `unrelated` (Seen sentences from a different photo) ·
`answer` (the sentence X came from; positive control) · `asserted` ("There is a X.": true for present
items, **false** for absent items; added at run time, so it is not in `items.jsonl`). Except for
`answer`/`asserted`, captions drop any sentence mentioning X's head noun.

### Score row fields

`item`, `kind` (present/absent), `lccn`, `x`, `wording`, `cond`, `variant`
(`text`, `orig`, `erased`, `control`, `cell6_i_j`, `row8_k`, `col8_k`), `key` (unique),
`logodds`, `logodds_capped`, `raw_logodds` (Yes vs No only), `z_yes`, `z_no`, `top_token`,
`top_is_yesno`; erase rows also have `control_boxes`, `control_overlap`. Boxes are normalized
`[x0, y0, x1, y1]`.

## Caveats

Labels and boxes are model-generated silver labels (loose boxes; some include print mounts). The
head-noun filter is a heuristic, and some borrowed "absent" objects are actually visible (about 5% of
absent items were judged present by eye and 13% ambiguous: see `eyecheck/c1_verdicts.tsv`). Many
"present" boxes miss a second instance of X elsewhere in the photo (`eyecheck/d1_verdicts.tsv`).
Inpainting is clean for small objects but redraws whole-frame or scene-type X.

## License

Photos: Farm Security Administration / Office of War Information collection, Library of Congress
Prints & Photographs Division, "no known restrictions on publication". Model outputs and annotations:
released with the GitHub repo for research use; follow the
[Qwen](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and
[Gemma](https://ai.google.dev/gemma/terms) model terms for the model-generated scores.
