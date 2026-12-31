# Gated steering: result data

Copied from the run folders on 2026-12-30 so the results can be checked without rerunning anything.
The write-up is section 28 of `../../RESULTS.md`. The method and the pre-set rules are in `../../GATED_STEERING.md`.
The run log is `../../LOG.md`.

Total size is about 9 MB. Model weights, activations and the learned-direction files (`learned.pt`, about 30 MB each) are not included.

## Models

| Folder | Status |
|---|---|
| `qwen3-vl-8b-instruct` | complete |
| `gemma-4-e4b-it` | complete |
| `qwen3-vl-4b-instruct` | complete |
| `internvl3-8b-hf` | stage 0 and learned directions only. Its check job failed (`failed_job_logs/`), so nothing after that was run. The failure was not diagnosed. |

## Files in each model folder

| File | What it holds | Written by |
|---|---|---|
| `stage0/methods.csv`, `stage0/curves.csv`, `stage0/units.csv`, `stage0/summary.json` | Stage 0: gates rebuilt from earlier runs, before any new model run | `scripts/gate_stage0.py` |
| `learned_auc.csv` | Validation AUC of each learned direction, by layer | `scripts/gate_learn.py` |
| `val/meta.s*.json`, `val/base.s*.jsonl.gz`, `val/steer.s*.jsonl.gz` | Validation runs (in shards), every candidate setting | `scripts/steer_gated.py` |
| `val_arms.csv` | Validation score of each arm at its chosen setting | `scripts/gate_select.py` |
| `frozen.json` | The settings fixed on validation data before the test runs: main arm, each arm's direction, layer, strength and gate threshold | `scripts/gate_select.py` |
| `test/`, `pope/`, `fresh/` | Raw runs on the test photos, POPE, and the fresh photos: `meta*.json`, `base*.jsonl.gz`, `steer*.jsonl.gz` | `scripts/steer_gated.py` |
| `results/{test,pope,fresh}_methods.csv` | One row per method: fix, broken, net and intervals | `scripts/analyze_gated.py` |
| `results/{test,pope,fresh}_units.csv` | One row per question: scores under every setting | `scripts/analyze_gated.py` |
| `results/{test,pope,fresh}_summary.json` | Verdict, method table, paired differences with intervals, controls | `scripts/analyze_gated.py` |

`explore/` holds the exploratory analysis of all three complete models (`GATED_STEERING.md` section 7), written by
`scripts/explore_gated.py`. `explore/suspect_labels.csv` lists absent questions where all three models say "yes" without a caption.

## Reading the raw files

- `base*.jsonl.gz`: one line per question, no steering. `L` is the answer score (log-odds of "yes" over "no"). `s` holds the gate scores. `group` and `label_ok` describe the question. `twin` is the same question without a caption.
- `steer*.jsonl.gz`: one line per question. `L` maps each setting to the answer score under it.
- A setting is named `direction:layer:strength`, with `@gate` added when a gate is used. Example: `push:21:3@probe_hard`.
- `rand1`..`rand10` are random directions used as a control.
- In the method tables, `net` = `fix` minus `broken`.

Read a compressed file with `zcat file.jsonl.gz | head`, or in Python with `gzip.open(path, "rt")`.

The `results/*_units.csv` files hold the same scores as the raw files in table form, so most analyses need only those.

## Notes

- `stage0/summary.json` and the files in `failed_job_logs/` contain file paths from the cluster where the runs were made.
- `commit` fields give the code version each run used.
