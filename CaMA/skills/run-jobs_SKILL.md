---
name: run-jobs-on-gpu
description: Runs a specified job using the directory's code and specified arguments on GPU clusters. Hands the record of every launch to the tracking-experiments skill, which keeps the list / history of jobs up to date. Use when asked to launch, rerun, or queue. Covers CaMA only, not the baselines.
---

# Running Jobs on the GPU Clusters

## Goal
Launch the requested runs on the right host and GPUs, using the experiment's existing launchers. Check
they started correctly and will survive a disconnect. Then hand the launch over to the tracking-experiments
skill, which records it. This skill does not edit `RUNS.md`.

## Before you start:
- Inputs needed:
  - **script and its arguments**, e.g. λ, loss, K
  - **data input**: the `.npz` files to train on: graph types (all or a subset, via `GRAPH_TAGS`), noise types (`linear_var_gaussian`,
    `anm_var_gaussian`, `nn_nn`), node sizes, shifted or knockout, % intervened. The launcher reads them as
    `<data root>/<graph>/data_p<N>_..._<noise>/dag_<k>_<shifted|knockout>.npz` (data root: `DATA_BASE`,
    default in the table below).
  - **host and GPUs**
- If the host or GPUs are not given, check which are free (step 1) and propose a split before launching.
- If the λ or data input is unclear, ask. A wrong sweep wastes hours of GPU time.
- Check that the data input is available on the target host before anything else, with a plain file
  check over SSH: every requested `dag_<k>_<interv>.npz` must exist, and its `dag_<k>/provenance.json`
  must list it (the DAG is fully generated). If any file is missing or not ready, **stop** and handle it
  as in step 2 (Data) before going on. The dry run in step 2 confirms it again: it reports missing data as
  `[NO DATA]` and unfinished DAGs as `[NOT READY]`.
- Read `CaMA/synthetic/RUNS.md`. It lists what is already running and which λ CaMA
  uses per noise type, so you don't duplicate a run or take busy GPUs.

## Machines and paths
| Host | Experiments root `<root>` | Data |
|---|---|---|
| `uhler8` (has `/data`) | `/data/linjeffe/CaMA/experiments/synthetic` | `/data/linjeffe/CaMA/synthetic` |
| `uhler10`, `uhler11`, `uhler12` | `/home/linjeffe/projects/CaMA/experiments/synthetic` | `/home/linjeffe/projects/CaMA/data/synthetic` |

Code: `~/modules/GRNTransformer/iclr/CLEAR_experiments/` on each host (the same layout as `CaMA/` in
this repo). The launchers pick these defaults themselves.

## Which launcher to use
Use these launchers. Do not loop over `python` calls by hand: the launchers queue one job per GPU, put
the smallest graphs first, skip finished runs (so a relaunch resumes) and record runtimes.

| Run | Launcher (in `CaMA/`) | Main settings |
|---|---|---|
| CaMA sweep, one graph type | `synthetic/run_scripts/run_<graph>.sh`, e.g. `run_e1_erdos.sh` (body: `run_common.sh`) | `GPU_LIST`, `NODE_SIZES`, `DATASETS`, `INTERV`, `PARTIAL_INTERV_FRAC`, `LAMBDA_SPARSE`, `OUT_BASE`, `DRY_RUN=1` |
| CaMA sweep, several graph types | `synthetic/run_scripts/run_common.sh` with `GRAPH_TAGS="<graph> ..."`, e.g. `GRAPH_TAGS="e1_erdos e2_sf" ./run_common.sh` (all five: `run_all.sh`) | `GRAPH_TAGS`, plus the same settings as one graph type |
| Rerun at a chosen λ | `synthetic/run_scripts/reruns/run_cama_<noise>_lam<λ>.sh`, e.g. `run_cama_nn_lam0.03.sh` | `LAMBDA`, `NODE_SIZES`, `GRAPHS`, `GPU_LIST`, `P1_BASE` (reuses Phase 1 checkpoints) |

To run only some graph types, list them in `GRAPH_TAGS` (`e1_erdos`, `e2_erdos`, `e4_erdos`, `e1_sf`,
`e2_sf`) and start `run_common.sh` once. Do not start one `run_<graph>.sh` per graph type: one launcher
puts every graph type's jobs in one shared queue, so no GPU sits idle waiting for one graph type to finish.
Select noise/mechanism types with `DATASETS` (`linear_var_gaussian`, `anm_var_gaussian`, `nn_nn`) and
node sizes with `NODE_SIZES`; they combine with `GRAPH_TAGS`. With several graph types, use `DATA_BASE` /
`OUT_BASE`, not `DATA_ROOT` / `OUT_ROOT` (the launcher refuses those with more than one graph type). A
subset writes to the same output folders as the full sweep (`<OUT_BASE>/<graph>/<INTERV>/`), so finished
jobs are skipped and a later full sweep resumes where it stopped.

For a new setting, e.g. a new λ, copy the closest script in `reruns/`. Give it a new
tag (`cama_<noise>_lam<λ>`) and its own `OUT_BASE`, so it never writes over earlier results.

## Steps

### 1. Pick GPUs
Run `nvidia-smi` on the host and map each process's PID to its user with `ps`. Use only GPUs that are
idle or already ours, with at least 20 GB free. If `GPU_LIST` is not set, the launcher picks every GPU
with 20 GB free itself (`MIN_FREE_MIB`, default 20000). If you set `GPU_LIST`, it does not check memory,
so check it yourself.

### 2. Prepare the host
- **Code:** sync it to the host with `git pull` in `~/modules/GRNTransformer`, or `rsync` the new script.
  Never edit `run_scripts/run_common.sh` on a host while a launcher there is running. Bash reads scripts
  while running them, and an edit killed a launcher before. `rsync` replaces the file in one step, so use
  it rather than editing in place.
- **Code version:** `run_common.sh` exits if the code on the host does not contain commit `3a20e2c`
  (the pair-level SHD fix), so its metrics stay comparable with earlier runs. If the dry run stops with
  this, update the code on the host (`git pull`). Set `ALLOW_OLD_CODE=1` only if the user asks.
- **Data:** if any requested data is missing or not ready on the target host, **stop and ask** before
  doing anything else. Tell the user which files are missing on which host, whether they exist (fully
  generated) on another host, e.g. uhler8 (`/data/linjeffe/CaMA/synthetic`), and ask whether to copy them.
  - If the user says yes: copy only the missing files with `rsync -a`, then check again (files present and
    listed in `provenance.json`) before going on.
  - If the user says no, or the data exists on no host: do not launch. Data generation is outside this
    skill.
- **Environment:** the `grn_transform` conda env exists on that host.
- **Dry run:** run the launcher with `DRY_RUN=1` and check the job count, the data and output folders,
  and the first command. Show these to the user if anything differs from what they asked for.

### 3. Launch so it survives a disconnect
```bash
ssh uhler8 'cd ~/modules/GRNTransformer/iclr/CLEAR_experiments/synthetic/run_scripts && mkdir -p <OUT_BASE>/logs &&
  GPU_LIST="1 2" nohup setsid ./<launcher> > <OUT_BASE>/logs/launch.$(date +%Y%m%d_%H%M).log 2>&1 < /dev/null &'
```
- `<launcher>` is `run_<graph>.sh` for a one-graph sweep, `run_common.sh` (with `GRAPH_TAGS="..."` set
  before `nohup`, like `GPU_LIST`) for several graph types, or `reruns/run_cama_<noise>_lam<λ>.sh` for a rerun.
- Use `nohup setsid … < /dev/null &`, so the run keeps going after the SSH session closes.
- To run one sweep after another on the same GPUs, chain them in one `nohup bash -c '…; …'` with its own
  log. Do not leave them waiting on this conversation.

### 4. Verify, then hand off
- After about a minute, check four things: the launcher process is alive; its log shows `N job(s) to
  run` with no `!!!` lines; the GPUs show our processes; the first job's `run.log` is being written.
- SSH can hang after printing "launched". Before relaunching anything, check for an existing process or
  log, so you don't start a duplicate.
- Hand the launch to the **tracking-experiments** skill, with: its purpose (why the user asked for it, in
  their words; ask if it is not clear), what was launched (data, λ, number of runs), host and GPUs, output folder, launcher log, start time and ETA.
  For the ETA, wait until the first jobs have run at least 2 epochs, then estimate as in step 4 of the
  checking-status-of-jobs skill; if no estimate is possible yet, say so.
  Do not edit `RUNS.md` yourself.
- Tell the user what was launched, where, how many jobs, the ETA, and the log path.

## Rules
- Launch only what was asked. Do not kill, cancel or requeue runs unless asked, and never touch another
  user's processes. If the requested GPUs are taken, say so and propose others.
- Do not use `FORCE=1` (rerun finished runs) unless asked. Relaunching the same launcher with the same
  settings and `OUT_BASE` to resume an interrupted run is fine: it skips finished jobs. Never point a
  run with different settings at an existing results folder; different settings go to different output
  folders.
- New or changed scripts stay uncommitted unless the user asks you to commit.
