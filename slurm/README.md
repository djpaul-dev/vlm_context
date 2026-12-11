# Slurm: running this project on Insomnia

All jobs go through `sbatch`; the login node is only for editing and submitting.

## Job scripts

| script | what it does |
|---|---|
| `env.sh` | shared setup sourced by every job (modules, conda env, HF cache paths) |
| `00_setup_env.sh` | builds the conda env in scratch (once) |
| `01_prepare.sh` | downloads data, images and the default model (once) |
| `01b_download_model.sh <repo>` | downloads another model into the HF cache |
| `02_smoke.sh` | tiny GPU test |
| `03_run.sh`, `03_run_gemma.sh` | array job: one line of a task file per task |
| `04_analyze.sh` | tables and figures for rounds 1–2 |
| `05_upload_hf.sh` | uploads data and outputs to the HF dataset (resumable) |
| `gpu_py.sh`, `cpu_py.sh` | run any one Python script on a GPU / CPU node |
| `tasks/*.txt` | task files: each line is the arguments for `scripts/run.py` |

## Running the pipeline (from the repo root, on the login node)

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

### Round 3

```bash
# extra models and inpainting weights
for m in Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it fashn-ai/LaMa; do sbatch slurm/01b_download_model.sh $m; done
sbatch slurm/01b_download_model.sh facebook/sam3 '*.json,*.txt,model.safetensors,*.jinja'

# filler, gradblur, globalblur, grey (one line of round3_a.txt per array task)
sbatch --array=1-4 slurm/03_run.sh slurm/tasks/round3_a.txt          # Qwen3-VL-4B
sbatch --array=1-4 slurm/03_run_gemma.sh slurm/tasks/round3_a.txt    # Gemma-4-12B

# inpainting (SAM3 + LaMa), then score the inpainted images
sbatch --time=01:00:00 slurm/gpu_py.sh scripts/inpaint.py
sbatch --mem=16G slurm/gpu_py.sh scripts/run.py --exp inpaint
sbatch --mem=48G --time=02:00:00 --export=ALL,VLMCTX_MODEL=google/gemma-4-12B-it slurm/gpu_py.sh scripts/run.py --exp inpaint

# hard absent X: rank candidates per model, eye-check sheets, build, score
sbatch --export=ALL,VLMCTX_MODEL=Qwen/Qwen3-VL-4B-Instruct slurm/gpu_py.sh scripts/hard_absent.py rank
sbatch --export=ALL,VLMCTX_MODEL=google/gemma-4-12B-it      slurm/gpu_py.sh scripts/hard_absent.py rank
# (CPU: hard_absent.py sheets / build, see the script)
sbatch --mem=16G slurm/gpu_py.sh scripts/run.py --exp hardabsent
sbatch --export=ALL,VLMCTX_MODEL=google/gemma-4-12B-it slurm/gpu_py.sh scripts/run.py --exp hardabsent

# Qwen3-VL-8B and Gemma-4-E4B: text-only + erase (round3_models.txt)
sbatch --array=1-3 --mem=32G --time=01:30:00 --export=ALL,VLMCTX_MODEL=Qwen/Qwen3-VL-8B-Instruct slurm/03_run.sh slurm/tasks/round3_models.txt
sbatch --array=1-3 --mem=32G --time=01:30:00 --export=ALL,VLMCTX_MODEL=google/gemma-4-E4B-it slurm/03_run_gemma.sh slurm/tasks/round3_models.txt

# tables and figures (CPU), then the four-model comparison
sbatch slurm/cpu_py.sh scripts/analyze_round3.py --out <outputs dir>/<model> --model <hf id>
sbatch slurm/cpu_py.sh scripts/compare_models.py
```

## Survival guide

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
