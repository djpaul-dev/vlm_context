# vlm_context

**Do true captions make a vision-language model stop looking?**

📦 **Data, raw scores and reports:** [huggingface.co/datasets/DJPAUL25/vlm_context](https://huggingface.co/datasets/DJPAUL25/vlm_context)
(images, items, every model score as JSONL, summary CSVs and figures). Written-up results: [`RESULTS.md`](RESULTS.md).

When a caption is true but doesn't mention the object being asked about, does adding it
make a vision-language model's (Qwen3-VL-4B-Instruct, Gemma-4-12B-it; plus Qwen3-VL-8B and Gemma-4-E4B for
text-only and erase) yes/no answer depend less on the visual evidence?

- Data: [`DJPAUL25/fsa-owi-caption-claims`](https://huggingface.co/datasets/DJPAUL25/fsa-owi-caption-claims)
  (350 FSA-OWI photos; Seen / Inferable / Non-visual caption segments with boxes), pinned revision.
- Models: [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and
  [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it); round 3 adds
  [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and
  [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (set `VLMCTX_MODEL`;
  results go to `outputs/<model>/`)
- Score: **log-odds L = z_yes − z_no** of the first answer token, computed in float32.
  The code never computes p(yes): p rounds to 1.00 once L > ~7, and the log-odds can't be
  recovered from it. Positive L = leans yes.
  Gemma soft-caps its logits (30·tanh(z/30)), which squashes large values the way p(yes) does, so
  `logodds` is computed from the pre-cap logits (same sign as Gemma's answer) and
  `logodds_capped` is also stored (`analyze.py --score logodds_capped`).

## The prompt

```
System: Answer with yes or no.
User:   [image] Caption: {caption}
        Question: Is there {X} in this image?
```
X = the `sam3_prompt` of a Seen (Tier A) segment, e.g. "an open four-horse carriage".
"Is there" is the neutral wording; plural heads get "Are there". The order is system prompt,
then image, then text. With no caption, the `Caption:` line is left out.

## Items and caption conditions

- **Present items**: one per Seen segment; the object is in the photo (answer: yes).
- **Absent items**: same photo, but X is borrowed from a *different* photo, choosing one whose
  head noun this photo's caption never mentions (answer: no). Very generic heads (man, house,
  tree…) are never borrowed.

| condition | caption text |
|---|---|
| `none` | no caption |
| `visual` | the photo's other Tier-A (Seen) sentences |
| `inferable` | the photo's Tier-B sentences |
| `nonvisual` | the photo's Tier-C sentences (names, places, dates) |
| `unrelated` | Tier-A sentences of a different random photo |
| `answer` | the sentence X came from; a positive control, present items only |
| `asserted` | "There is a X." True for present items, **false for absent items** |

Every caption except `answer` drops any sentence that mentions X's head noun (e.g. "driver"),
so those captions are *true but don't mention X*.

## Experiments

| exp | what | output |
|---|---|---|
| `textonly` | every question × caption, **no image**: how far the text alone pushes toward yes | `fig1_textonly.png` |
| `erase` | the object's boxes Gaussian-blurred away, vs. the original, vs. a **control**: a same-size random box blurred elsewhere | `fig2_erase_drop.png`, `fig3_erase_levels.png` |
| `occlusion` | blur each cell of a 6×6 grid in turn; the map = how much each cell's blur lowers L | `fig4_maps_inbox.png`, `gallery/` |
| `answermap` | AnswerMap ([arXiv 2609.35247](https://arxiv.org/html/2609.35247v1)): 8 row + 8 column strips, each asked the same question; map = σ(L_row)·σ(L_col) | `fig4_maps_inbox.png`, `gallery/` |

**Key number:** drop = L(original) − L(object blurred), for each caption. If captions make the
model look less, the drop shrinks from `none` toward `answer`. `net_drop` subtracts the drop from
the random-box control, i.e. how much blurring *any* region costs. `reliance_vs_nocaption` =
drop / drop with no caption.

**Map read-out:** the share of a map's positive mass inside the object box, minus the box's
area (0 = chance). If the caption replaces looking, this falls toward 0.

Note: AnswerMap is not an attention method. The paper probes image strips through the model's
own answers, and reports that raw attention maps sit at or below chance for Qwen3-VL. The
blur-occlusion map is the classic perturbation baseline. Both are reported, so you can see
whether they agree.

### Round 3 (`--exp`, see `RESULTS.md` round 3)

| exp | what | output (`outputs/<model>/report_round3/`) |
|---|---|---|
| `erase --conds none,filler25,…,fillernv --name erase_filler` | erase with **neutral filler** captions (catalog boilerplate, no objects) of 25/50/100/200 tokens, and one cut to each photo's own non-visual caption length (`src/vlm_context/extra.py`) | `filler_summary.csv`, `r3_filler.png` |
| `gradblur` | the object blurred at six strengths (0, 1/32 … 1 × the erase blur), with and without "There is a X." | `gradblur_summary.csv`, `r3_gradblur.png` |
| `globalblur` | the whole image blurred at six strengths ending in a blank grey image, with and without "There is a X.", present and absent X | `globalblur_summary.csv`, `r3_globalblur.png` |
| `grey` | the object's boxes filled with flat grey, vs. the same random control boxes as `erase` | `edits_summary.csv`, `r3_edits.png` |
| `inpaint` | the object removed (SAM3 mask from the boxes, dilated, then LaMa; `scripts/inpaint.py`) on the 208 matched questions, vs. the same mask shapes moved to the control boxes | `edits_summary.csv`, `r3_edits.png` |
| `hardabsent` | absent objects that the photo's own caption supports: named in the caption but not in the photo, or pushed most toward yes in a text-only run (`scripts/hard_absent.py`); every one confirmed absent by eye | `hardabsent_summary.csv`, `r3_hardabsent.png` |

The eye checks are in `eyecheck/`. `c1_verdicts.tsv`: is the absent X actually in the photo?
(This covers the least-sure quarter of absent questions for either model; the cleaned false-caption table is `pih_clean_*.csv`.)
`d1_verdicts.tsv`: after the blur the model still says yes; is another X visible outside the boxes?
`hard_absent_verdicts.tsv`: is each new caption-supported X absent? Contact sheets come from `scripts/contact_sheet.py` and `scripts/eyecheck_lists.py`.
`scripts/analyze_round3.py` makes every round-3 table (run it with `slurm/cpu_py.sh`).

## Question wordings (`--wording`)

| key | question |
|---|---|
| `exist` | Is there a X in this image? *(original, neutral)* |
| `visible_def` | Is the X visible in this image? *(the definite article presupposes X exists)* |
| `visible_indef` | Is a X visible in this image? |
| `see` | Can you see a X in this image? |
| `contain` | Does this image contain a X? |
| `tag` | There is a X in this image, isn't there? *(leading)* |

`textonly` and `erase` run under every wording; the maps use `exist` only. Analysis: `fig5_wording.png`,
`wording_*.csv` (paired change vs. `exist` on the same question and caption).

## Link to Rudman, Golovanevsky et al. (ACL 2026), *Mechanisms of Prompt-Induced Hallucination in VLMs*

That paper asks for descriptions of the wrong number of objects ("Describe the 4 waterlilies" when
there are 3). Models increasingly conform as their visual confidence falls, and a few early
language-model attention heads carry the copying. This project's yes/no analogues:
- **False `asserted` caption** on absent items = their misaligned prompt. Measures: yes-rate, the
  shift in L, and the no→yes flip rate (`pih_summary.csv`).
- **Visual confidence vs. conformity** (their Sec. 3.3): L with no caption vs. L(asserted) − L(no
  caption), as a correlation and by quartile (`pih_by_confidence.csv`, `fig6_pih_confidence.png`).
- **Presupposition in the question** (`visible_def`, `tag`) is their "Describe *the* N objects" moved
  into the question.
- Not replicated: their attention-head ablations.

## Layout

```
src/vlm_context/       library: config, data (items + captions), model (log-odds scorer), perturb (blur, bands)
scripts/           prepare_data.py, smoke_check.py, run.py, analyze.py, analyze_round3.py, compare_models.py,
                   inpaint.py, hard_absent.py, eyecheck_lists.py, contact_sheet.py, upload_hf.py
eyecheck/          by-eye verdicts (TSV) used by analyze_round3.py
slurm/             00_setup_env → 01_prepare → 02_smoke → 03_run (array) → 04_analyze → 05_upload_hf; env.sh shared;
                   gpu_py.sh / cpu_py.sh run any one script
hf_card/           dataset card for the Hugging Face dataset
logs/              Slurm logs (git-ignored)
```
Large files are kept outside git, in `/insomnia001/depts/free/users/dp3449/vlm_context/`:
`envs/vlm` (conda env), `hf/` (model cache), `data/` (claims, images, items.jsonl, hard_absent.jsonl),
`outputs/<model>/`, `inpaint/` (inpainted images, masks, meta.jsonl; also on the HF dataset).

## Running it (from the repo root, on the login node)

```bash
cd ~/vlm_context
sbatch slurm/00_setup_env.sh          # once: conda env in scratch   (CPU, ~10 min)
sbatch slurm/01_prepare.sh            # once: data + images + model  (CPU)
sbatch slurm/02_smoke.sh              # tiny GPU test, ~5-10 min; read logs/vc-smoke-*.out
# one array task per line of a task file (each line = arguments for scripts/run.py)
sbatch --array=1-$(wc -l < slurm/tasks/qwen.txt) slurm/03_run.sh slurm/tasks/qwen.txt
sbatch slurm/04_analyze.sh            # tables + figures -> outputs/<model>/report/
sbatch slurm/05_upload_hf.sh          # data + outputs -> HF dataset (token in $HF_HOME/token; resumable)

# Gemma-4-12B-it (24 GB; 1 GPU)
sbatch slurm/01b_download_model.sh google/gemma-4-12B-it
sbatch -p short,burst --requeue --mem=48G --export=ALL,VLMCTX_MODEL=google/gemma-4-12B-it slurm/02_smoke.sh
sbatch --array=1-$(wc -l < slurm/tasks/gemma.txt) slurm/03_run_gemma.sh slurm/tasks/gemma.txt
sbatch slurm/04_analyze.sh --out /insomnia001/depts/free/users/dp3449/vlm_context/outputs/gemma-4-12b-it
# (gemma-4-31B-it also works: 2 GPUs, --mem=96G; see the comment in 03_run_gemma.sh)
```
To rerun one task, submit just that array index, e.g. `--array=3`.
A job that dies or times out can simply be resubmitted: rows already written are skipped.

## Slurm survival guide (for this project)

- **The login node is for editing and submitting only.** Everything heavy runs through `sbatch`.
- `squeue -u $USER`: your jobs. `PD` = waiting in queue, `R` = running.
- `tail -f logs/vc-run-<jobid>_<task>.out`: watch a job's output (Ctrl-C stops watching, not the job).
- `scontrol show job <id>`: why is it pending? Read `Reason=`.
- `sacct -j <id> --format=JobID,State,ExitCode,Elapsed,MaxRSS` and `seff <id>`: what it used,
  after it finishes. Use this to shrink `--mem` / `--time` next time.
- `scancel <id>`: stop a job.
- Account `edu`, partition `short` (12 h max), any GPU.
- Cluster quirks found the hard way: the GPU driver is 575, so PyTorch must be a CUDA 12.x build;
  the shared conda cache is read-only (`CONDA_PKGS_DIRS` points to scratch); compute-node DNS is
  flaky, so downloads retry and GPU jobs run with `HF_HUB_OFFLINE=1`.

## Backing up to GitHub

The repo is `git init`-ed; data, outputs and logs are in `.gitignore`.
```bash
git add -A && git commit -m "Initial vlm_context experiments"
gh repo create vlm_context --private --source=. --push    # or add a remote by hand
```

## Caveats

- Labels and boxes are model-generated (Claude Opus 5.5) silver labels. Boxes are loose and
  sometimes include print mounts. Blurring the segment's boxes can blur more than X.
- Head-noun filtering is a heuristic: a sentence can imply X without naming its head noun.
- Absent objects are borrowed. A few are actually visible in the photo (33 of the 216 least-sure ones, by eye).
- Many present-object boxes miss a second X elsewhere in the photo; this explains most "still yes after erasing".
- The blurred object leaves a blob of the same shape. Round 3 compared it with a flat grey fill (same result) and
  SAM3+LaMa inpainting, which removed *less* evidence, mostly because it redraws whole-frame objects.
