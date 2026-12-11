# CaMA: Causal Attention Masking — agent skills for running experiments

**Project summary (scope, claim, evidence, limits): [summary.md](summary.md)**

This repository is a simplified version of my research code for CaMA, packaged with three Claude Code
skills that automate the repetitive parts of running its experiments on shared GPU clusters.

## The project

CaMA learns a causal graph (a DAG) between variables from observational and interventional data, as in
gene regulatory network inference. It works in two phases:

1. **Phase 1, pretraining:** a transformer learns the conditional distribution of each variable given
   the others, from both observational and interventional samples.
2. **Phase 2, graph learning:** graph parameters (γ for edge existence, θ for edge direction) are learned
   on top of the pretrained model by masking its attention with sampled graphs. Gradient estimators
   (REINFORCE-style, inspired by ENCO) update the graph, with a sparsity penalty λ per edge, while the
   model keeps adapting to the current graph.

I evaluate it on synthetic data: five graph types (Erdős–Rényi and scale-free), three noise models
(linear, additive nonlinear, neural network), 10 to 500 nodes, with full or partial interventions.
Each configuration is a separate job, so one experiment is tens to hundreds of GPU jobs spread over four
lab machines (uhler8, uhler10–12) shared with other users.

## What's in this repo

```
.claude/skills/
  run-jobs-on-gpu/           launch CaMA runs on the clusters
  checking-status-of-jobs/   check progress, health and ETA of running CaMA jobs
  tracking-experiments/      keep RUNS.md, the record of every run, up to date
CaMA/
  skills/                    copies of the three skills above, easy to browse:
                             run-jobs_SKILL.md, check-status_SKILL.md, track-experiments_SKILL.md
  model/                     the CaMA method; entry point train_then_discover.py (Phase 1 and 2)
  synthetic/
    README.md                setup, results so far, and how to reproduce them (start here)
    data_generation/         the synthetic data generator and its sweep scripts (all 5 graph types)
    run_scripts/run_common.sh          the launcher: GPU queue, resumable, records runtimes
    run_scripts/run_all.sh, run_<graph>.sh   sweep wrappers (all 5 graph types)
    run_scripts/reruns/run_cama_nn_lam0.03.sh   rerun at a chosen λ, reusing Phase 1
    example_data/            the cluster's 10-node data (DAG 1) and each method's result on it
    example_run/             run_cama.sh, run_baselines.sh: run on example_data (laptop CPU), check vs the cluster
    RUNS.md                  example run record, in the format tracking-experiments maintains
  baselines/                 ENCO, PACER, PACER-analytic, DCDI, GIES, IGSP (Gaussian / RCIT): wrappers,
                             run_all.sh sweep, setup_external.sh (original code at pinned commits)
setup_envs.sh, envs/         conda environments pinned to the versions the cluster runs used
```

To reproduce the results, see [`CaMA/synthetic/README.md`](CaMA/synthetic/README.md).

## The skills

I picked these three by searching my past Claude Code sessions for tasks I asked for repeatedly:
launching runs, asking "status?" / "how much longer?", and updating the list of runs and where their
results are.

| Skill | Task | Changes things? | Relies on |
|---|---|---|---|
| **run-jobs-on-gpu** | Launch a sweep or rerun: pick free GPUs, check the data exists (stop and ask if not), dry run, launch so it survives a disconnect, verify it started | Launches only | `run_common.sh`, the wrappers, `RUNS.md` (selected λ) |
| **checking-status-of-jobs** | Find our CaMA jobs on all hosts, count done / failed / running, check logs for errors, estimate time to finish | Read-only | Files the launcher and model write (`metrics_log.json`, `timing.json`, `job_times.csv`, the launcher log, per-epoch lines in `run.log`) |
| **tracking-experiments** | Record each run's purpose, data, output, host, time and status in `RUNS.md`; find runs with no record | Edits only `RUNS.md` | `code_version.txt` and the launcher log written by `run_common.sh` |

How they connect: run-jobs-on-gpu hands each launch (including why it was run) to tracking-experiments,
which is the only skill that edits `RUNS.md`. checking-status-of-jobs reads `RUNS.md` but never edits
it; when it finds the record out of date, it offers to run tracking-experiments.

Design choices shared by all three:
- **Facts from the run itself.** Paths, totals and progress come from the processes and the files the
  launcher writes, not from folder-naming rules or from memory, so partial runs, reruns that reuse
  Phase 1, and custom output folders all work.
- **Narrow permissions.** Only run-jobs-on-gpu starts anything; nothing kills, moves or deletes runs
  unless I ask in that turn.
- **CaMA only.** The baselines are out of scope, to keep each skill focused.

## What is left out, and why

- **The generated data and results** (about 300 GB of data); the scripts regenerate them.
- **The baselines' original code** (ENCO, PACER, DCDI); `CaMA/baselines/setup_external.sh` fetches it at the
  pinned commits. The wrappers that run it are included; the skills cover CaMA only.
- **Other experiments** (timing and interpretability runs).
- **Plotting.**

## Notes

- `CaMA/synthetic/RUNS.md` is an **example**: the runs are real, but its counts, GPUs, times and log
  names are illustrative.
- The scripts use my cluster folders (`/data/linjeffe/...`, `/home/linjeffe/...`) when they exist, and
  folders inside this repository otherwise, so they run elsewhere without changes.
- On the clusters, `run_common.sh` refuses to run on code older than commit `3a20e2c`
  (`ALLOW_OLD_CODE=1` overrides); this repository's copy of the model already includes that change.
- The 10-node example run (`CaMA/synthetic/example_run/`) has been run from this repository on a laptop CPU (results in
  `CaMA/synthetic/README.md`); the full sweep runs on the clusters.

## How AI was used

- **Session search:** Claude searched my past Claude Code sessions for tasks I asked for more than once.
  I chose which of those to turn into skills.
- **Skills:** I wrote the skill names and descriptions and set what each should and should not do;
  Claude drafted the step-by-step text, checked every rule against the launcher and model code, and
  revised it as I reviewed it section by section.
- **This repo:** Claude copied and trimmed the code from my research repository, wrote the example
  `RUNS.md`, and drafted this README. I reviewed and approved this README
- **How I checked:** I read over each SKILLS.md file to make sure that my specifications were properly described. I change some guidelines to fit my specifications such as what information should be printed back to me for each skill. 
