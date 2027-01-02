# Push-back: result data

Copied from the run folders on 2026-12-30 so the results can be checked without rerunning anything.
The write-up is section 29 of `../../RESULTS.md`. The method and the pre-set rules are in `../../PUSHBACK.md`.
The run log is `../../LOG.md`.

Total size is about 6 MB. Model weights and the tensor files (`means.pt`, `attr_*.pt`) are not included.

## Models

| Folder | Part that passed the gate | Report verdict |
|---|---|---|
| `gemma-4-12b-it` | `mlp:29-35` | CIRCUIT |
| `qwen3-vl-4b-instruct` | `mlp:24` | NOT CONFIRMED |
| `internvl3-8b-hf` | `attn:17` | ATTENTION PART (the unit rule does not apply) |
| `qwen3-vl-8b-instruct` | none | no later stage run |
| `gemma-4-e4b-it` | none | no later stage run |

`pushback_compare.csv` has one row per model and part, across all five models.

The CIRCUIT verdict is not reliable: see `../../PUSHBACK.md` section 8.

`explore/` holds the exploratory analysis of all five models (`../../PUSHBACK.md` section 9), written by `scripts/explore_pushback.py`.

## Files in each model folder

`<part>` is the part name without the colon, for example `mlp29-35`.

| File | What it holds | Written by |
|---|---|---|
| `meta.json` | Model, code version, library versions, number of cases | `scripts/pushback_ablate.py` |
| `ablate_val.jsonl`, `ablate_test.jsonl` | One line per case: answer score with each part replaced by zero, by its mean, or by its value from the caption-free twin | `scripts/pushback_ablate.py` |
| `ablate_summary.csv` | The check for each part, split and replacement, with intervals | `scripts/analyze_pushback.py` |
| `parts.json` | Parts that passed the gate | `scripts/analyze_pushback.py` |
| `swap_<part>.jsonl`, `swap_<part>_info.json` | Top-k units given their caption-free values, with random-unit controls | `scripts/neuron_attr.py` |
| `path_blocks_<part>.jsonl`, `path_heads_<part>.jsonl`, `path_final_<part>.jsonl`, `path_picks_<part>.json` | Path patching: which earlier blocks and heads feed the part, and the final run on the picked ones | `scripts/path_patch.py` |
| `results/<part>_units.csv`, `<part>_top_units.csv` | Effect by number of units; the top-ranked units | `scripts/analyze_pushback.py` |
| `results/<part>_paths.csv`, `<part>_attention.csv`, `<part>_positions.csv`, `<part>_captions.csv` | Sender effects, attention of the picked heads, position totals, effect by caption type | `scripts/analyze_pushback.py` |
| `results/summary.json` | The report verdict and the numbers behind it | `scripts/analyze_pushback.py` |

Models where no part passed the gate have no swap or path files.

## Reading the raw files

- `L` is the answer score (log-odds of "yes" over "no"). In `ablate_*.jsonl` it is keyed by caption (`asserted`, `none`, ...) and then by `part|replacement`; `base` is the unchanged model.
- `kind` is `borrowed`, `blurred` or `present`; `group` is `absent` or `present`; `label_ok` marks labels that are not questionable.
- The "check" is the rise of the score under a false caption minus the rise without a caption, with the object absent.

## Notes

- `failed_job_logs/` holds the first comparison job, which failed because one model's config was in a second cache folder, and the rerun that succeeded. No script was changed between the two.
- These logs contain file paths from the cluster where the runs were made.
- `commit` fields give the code version each run used.
