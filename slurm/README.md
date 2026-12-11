# Slurm survival guide (for this project)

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
