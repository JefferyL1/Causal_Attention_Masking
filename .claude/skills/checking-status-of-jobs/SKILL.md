---
name: checking-status-of-jobs
description: Use when asked to check the status of our CaMA jobs running on the GPU clusters (uhler8, uhler10, uhler11, uhler12), including short prompts like "Status?", "Status of the sweep?", "Are there free GPUs?", "How much longer?", or "What jobs are running?". Requires verifying the status and results before answering. Covers CaMA runs only, not the baselines.
---

# Checking Status of Jobs

## Goal
When prompted to check the status of a job, verify that the specified CaMA jobs are actively running on the GPU cluster, the current outputs/results are normal (no errors or unexpected divergence), and provide a rough estimate for the time to completion (if available). 

## Before you start:
- Inputs needed: cluster to check (or all if unclear), specifications of jobs to check
- If the request names no jobs ("Status?"), find them on the machines: on every host, list our processes
  (user `linjeffe`) and keep the ones that match a CaMA run, i.e. a Python process running
  `train_then_discover.py` (Phase 1 or Phase 2) or a CaMA launcher (`run_<graph>.sh`, `run_cama_*.sh`;
  both run `run_common.sh` inside them). A Python process's `--save_path` argument is its job folder.
  Ignore our other processes, e.g. baselines (ENCO, PACER, DCDI, GIES, IGSP); if asked about them, say
  this skill does not cover them. If it names no cluster, check all four.
- Read `CaMA/synthetic/RUNS.md` for each run's expected total, output root and launcher log. It is a
  snapshot (see its date) and may be stale: the processes on the machines decide what is running. Say
  where the file and the machines disagree, e.g. a running CaMA job that `RUNS.md` does not list.

## Machines and paths
| Host (ssh alias) | Has `/data` | Experiments root `<root>` | Data |
|---|---|---|---|
| `uhler8` | yes | `/data/linjeffe/CaMA/experiments/synthetic` | `/data/linjeffe/CaMA/synthetic` |
| `uhler10`, `uhler11`, `uhler12` | no | `/home/linjeffe/projects/CaMA/experiments/synthetic` | `/home/linjeffe/projects/CaMA/data/synthetic` |

- Code on every host: `~/modules/GRNTransformer/iclr/CLEAR_experiments/`.
- The GPUs are shared with other users (e.g. `rzhang`). A busy GPU is not necessarily ours.
- uhler10–12 clocks run ~30–45 min behind uhler8. Give times with the host they come from.

## Steps

### 1. Reach each host (in parallel, read-only)
Use one SSH call per host, all in the same turn, with `-o BatchMode=yes -o ConnectTimeout=10`:
```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 uhler8 '
  hostname; date; uptime
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
  ps -eo user,pid,etime,pcpu,rss,args --sort=-etime | grep -E "python|run_.*\.sh" | grep -v grep
  free -g | head -2'
```
- Map each GPU process's PID to its user with `ps`, so you can say which GPUs we hold, which another
  user holds, and which are free.
- If a host does not answer, say so and keep going with the others. Do not guess its state.

### 2. Count progress from the run's own records
Take every path from the run itself, not from folder-naming rules (partial runs, other losses and reused
Phase 1 checkpoints all change the folder names).
- **Launcher log:** for a running launcher, read its path from the process itself:
  `readlink /proc/<launcher pid>/fd/1` (the file its output goes to). For a launcher that has finished,
  take the path from `RUNS.md` or the launch command.
- **Output root and total:** read the launcher log's header. `run_common.sh` prints one line per graph,
  `  <graph>: data <data root>   out <output root>`, and a summary,
  `N job(s) to run, M already done, W waiting for data`. Total = N + M; W are jobs whose data is not
  generated yet.
- **Running jobs:** each live `train_then_discover.py` process from step 1. Its `--save_path` is the job's
  folder for the current phase. In Phase 2, `--pretrained_model_path` points to the Phase 1 checkpoint,
  so it gives the Phase 1 folder too (which may sit under another root when Phase 1 was reused).
- **Finished jobs**, in this run's Phase 2 folder only: the parent folder of the running jobs'
  `--save_path` (e.g. `<output root>/graph_learning/`). The output root can also hold other settings'
  results (e.g. `graph_learning_mse/`), so do not search the whole root. If no job is running, take it
  from a `!!!` line's path if there is one; otherwise from the header's `K=` and `losses`:
  `graph_learning/` for nll with K=1, `graph_learning_<loss>/` for another loss, and `_k<K>` appended
  when K ≠ 1 (e.g. `graph_learning_nll_k5/`). Say which folder you counted.

| File | Meaning |
|---|---|
| non-empty `metrics_log.json` (not `[]`) | **done** |
| `timing.json` with `"status": "phase1_failed"` or `"phase2_failed"` | **failed** (also a row in `job_times.csv` at the output root) |

```bash
find <phase 2 folder> -name metrics_log.json -size +2c | wc -l                      # done
grep -l '"status": "phase[12]_failed"' -r <phase 2 folder> --include=timing.json    # failed
```
- **Launcher log, per job:** `[GPU g] HH:MM Phase 1 …`, `Phase 2 …` and `done …` lines, each naming
  `<graph> <loss> <data>/<dag>`. A job whose last line is `Phase 1` or `Phase 2`, with no `done` or `!!!`
  line and no live process, is **stalled or orphaned**. Grep the log for `!!!`: it marks a failed job (with
  the path to its `run.log`) or a GPU that stopped taking jobs.
- Report `done / total`, plus the counts running, failed and left (total − done − running − failed).

### 3. Check that the outputs look healthy
For every running job, look at the last lines of the `run.log` in its `--save_path` folder:
```bash
tail -n 20 <job>/run.log
grep -iE 'traceback|error|nan|inf|out of memory|killed|cuda' <job>/run.log | tail
```
Flag these:
- Python tracebacks, `CUDA out of memory`, `Killed` (host out of RAM), and losses that are `nan` / `inf`
  or growing.
- The same output folder being written by two processes (a duplicate launch). SSH launches can hang after
  printing "launched", so a job may have been started twice.
- A process holding a GPU at 0% utilization for a long time, or a launcher whose workers have all exited
  while jobs are still left in its queue.

### 4. Estimate time to completion
Running jobs come from their measured per-epoch rate. The rest of the queue comes from runtimes of
finished jobs, from this queue or from earlier runs.
- **Running jobs.** CaMA writes one line per epoch to the `run.log` in its `--save_path` folder:
  `[pretrain epoch e/N]` in Phase 1 and `[graph epoch e/N]` in Phase 2. The lines
  have no timestamps. Each phase is its own Python process, so take the phase's elapsed time from that
  process's `ps etime`. Seconds per epoch = elapsed / e; time left in this phase = (N − e) × seconds per
  epoch. Wait for at least 2 epochs: the first includes model compilation, so early estimates run high.
- **Finished-job runtimes.** Every finished job has `phase1_seconds`, `phase2_seconds` and
  `total_seconds` in `job_times.csv` at its output root (from the launcher log's header), one row per
  job; the same values are in the job's Phase 2 folder as `timing.json`. Only use rows with `status`
  `ok`. Match on node size and noise type (`nn_nn` uses the flow head and runs slower). Prefer jobs from
  this queue; if none of that size has finished, use the `job_times.csv` of an earlier run (output roots
  from its launcher log or `RUNS.md`) and say so.
- **Phase 1 reuse.** If `phase1_seconds` is `reused`, Phase 1 was skipped because a checkpoint already
  existed (reruns with `P1_BASE`). Count only Phase 2 for queued jobs whose checkpoints exist.
- **A running job still in Phase 1:** its time left = Phase 1's time left + the median finished
  `phase2_seconds` for that size.
- **Queued jobs:** median finished `total_seconds` (or `phase2_seconds` with reuse) for that size × the
  number of queued jobs of that size. Queued = step 2's "left" (total − done − running − failed); the
  launcher runs small graphs first, so split them by size in that order.
- **Queue finish:** (sum of queued estimates) / number of GPUs on that queue, plus the longest time left
  among running jobs. The queue runs small graphs first, so the 500-node jobs decide the finish time.
- Give the finish time on that host's clock as a range (from the fastest and slowest matching finished
  jobs), and say what it rests on: which running job and how many epochs measured, and which finished
  jobs (this queue or an earlier run).

## Report
Lead with the answer: whether everything is running as expected, and when it should finish. Then give
one table:

| CaMA run (graph · noise · λ) | Host · GPUs | Done / total | Running | Failed | ETA |
|---|---|---|---|---|---|

Follow it with:
- **Needs attention:** failures, stalls, duplicates and errors, each with the path to the log.
- **Free GPUs:** per host, and which GPUs other users hold.
- Anything in `RUNS.md` that no longer matches the machines.

Keep it short. For a plain "Status?" a few lines are enough.

## Rules
- This skill only reads. Do not kill, cancel, relaunch, requeue or move jobs, and do not edit files on
  the hosts, unless the user asks you to in this turn. If something should be done, recommend it and
  wait for the user to say so.
- Do not report a job as running because a launch printed "launched". Confirm there is a live process
  and a `run.log` that is still being written.
- Do not edit `RUNS.md`. If it no longer matches the machines, say so and offer to run the
  tracking-experiments skill, which owns that file.
