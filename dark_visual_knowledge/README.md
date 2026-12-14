# Dark visual knowledge

A follow-up to the vlm_context study. When a caption makes a VLM say "yes" to an object the image
does not support, is the visual evidence of absence still encoded but overridden ("dark"), or is it
lost? Which interventions bring it back?

Everything for this follow-up lives in this directory. The rest of `~/vlm_context` is used read-only:
the item lists, cached verdicts, the `vlm_context` package (`YesNoScorer`, prompts, perturbations) and
`slurm/env.sh`.

## Documents

| file | contents |
|---|---|
| `AUDIT.md` | what is reused, the image-first structural fact, Phase-0 decisions, pilot numbers |
| `PLAN.md` | stages, GPU-hour estimates, what was deferred and why |
| `RESULTS.md` | pre-registered rules (section 0), then results; the only place new findings are written |
| `LOG.md` | chronological log: submissions, GPU hours, failures, deviations |
| `configs/run.json` | model revisions, software versions, seeds, splits, thresholds |
| `handcheck/README.md` | the 280-item human check sheet and how to score it (Cohen's κ) |

## Layout

```
src/dvk/       common.py (Runner: prompt building, positions, hooks, patching), store.py, stats.py
scripts/       build_items, extract, readout, analyze_darklost, patch, analyze_layers, analyze_patch,
               rescue, analyze_rescue, invariance, sanity, build_handcheck, kappa; dev/ = one-off checks
slurm/         gpu_py.sh (generic GPU job), cpu_py.sh, cpu_run.sh (srun one-shot CPU), pilot.sh, rescue.sh
data/          splits.json (seed 0, by photo), units.jsonl (8,971 units)
outputs/ ->    /insomnia001/depts/free/users/dp3449/vlm_context/dvk_outputs/<model>/...  (not committed)
figures/       figures for RESULTS.md
handcheck/     hand-check sheets
```

## Pipeline

Run everything from this directory. GPU work goes through Slurm (see `../slurm/README.md` for the
cluster). Every script resumes from its own output.

```
python scripts/build_items.py                                          # once; CPU, light
sbatch --export=ALL,VLMCTX_MODEL=<hf id> slurm/gpu_py.sh scripts/extract.py --name main [--shard i --nshards n]
sbatch --export=ALL,VLMCTX_MODEL=<hf id> slurm/gpu_py.sh scripts/patch.py --name main [--shard i --nshards n]
sbatch --export=ALL,VLMCTX_MODEL=<hf id> slurm/rescue.sh
bash slurm/cpu_run.sh <hf id> "scripts/sanity.py --name main"
bash slurm/cpu_run.sh <hf id> "scripts/readout.py --name main"           # probes, validation, item calls
bash slurm/cpu_run.sh <hf id> "scripts/analyze_darklost.py --name main"  # dark / lost tables
bash slurm/cpu_run.sh <hf id> "scripts/analyze_layers.py --name main"    # logit lens, patch curves
bash slurm/cpu_run.sh <hf id> "scripts/analyze_patch.py --name main"     # val->test layer choice, similarity choice, dark vs lost
bash slurm/cpu_run.sh <hf id> "scripts/analyze_rescue.py --name main"    # B1, B2, B3 cross-tab
```

Each analysis writes CSVs under `outputs/<model>/main/{readout,layers,rescue}/`.
