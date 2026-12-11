# Causal Attention Masking (CaMA)

## Project scope
We would like to develop a method to utilize transformers for scalable causal discovery, building on previous methods for differentiable discovery of the underlying causal graph from observational and interventional data. The goal is to learn a sparse attention mask that restricts our transformer-based model and corresponds to the causal graph of the underlying system.

## Claim
We have developed a scalable transformer-based method for causal discovery that is able to scale to large networks while discovering the causal graph accurately when interventional data is available. Our main innovation is the use of a sigmoid-attention based gradient estimator that estimates the gradient for a specific edge while sampling only one graph. 

## Evidence
Full details, setup and reproduction steps are in [`CaMA/synthetic/README.md`](CaMA/synthetic/README.md).

**Metric.** Structural Hamming distance (SHD) measures the number of edge flips, removals, or additions needed to go from the learned graph to the true DAG (lower is better, a reversed edge costs 1, `CaMA/model/metrics.py`). We also report precision and recall of directed edges. The learned graph is the last graph epoch's edges with γ > 0 (edge existence parameter) and θ > 0 (edge direction parameter).

**Data.** Synthetic, from the DCDI generator: 5 graph types (Erdős–Rényi with expected degree 1, 2, 4; scale-free with 1 or 2 parents per new node) × 3 noise / mechanism models (linear Gaussian, additive nonlinear (GP) Gaussian, neural network) × 10 / 50 / 100 / 500 nodes (10 / 5 / 5 / 5 random DAGs each), 1000 × nodes samples, with a perfect intervention on every node (shifted to N(2, 1)). 375 datasets in total.

**Compared against.** ENCO, PACER, PACER-analytic, DCDI, GIES, IGSP (Gaussian CI tests) and IGSP (RCIT), on the same 375 datasets. These represent SOTA causal discovery methods (ENCO, PACER) and standard baselines. For proper comparison, we tuned a λ for SOTA methods in the same way as our data by using a λ sweep on held-out data (50 nodes, different seed).

**Runs so far.** All 375 CaMA runs are done. Mean SHD per node size, averaged over the 5 graphs × 3 noise models (runs finished / attempted in parentheses; "–" means the method did not finish in 6 h or ran out of memory):

| Method | 10 nodes | 50 | 100 | 500 |
|---|---|---|---|---|
| **CaMA** | **2.1** (150/150) | **19.6** (75/75) | **32.1** (75/75) | **188.8** (75/75) |
| ENCO | 5.8 (150/150) | 36.3 (75/75) | 73.3 (75/75) | – |
| PACER | 4.3 (150/150) | 46.5 (75/75) | 128.5 (75/75) | 8729.3 (75/75) |
| PACER-analytic | 12.1 (150/150) | 78.8 (75/75) | 172.3 (75/75) | 1006.1 (75/75) |
| DCDI | 5.4 (150/150) | 41.1 (75/75) | – | – |
| GIES | 12.8 (150/150) | 230.6 (75/75) | 681.9 (75/75) | 8466.8 (72/75) |
| IGSP (Gaussian tests) | 12.3 (150/150) | 161.8 (75/75) | 405.1 (75/75) | 2406.9 (50/60) |
| IGSP (RCIT) | 6.2 (150/150) | 373.4 (75/75) | 1962.5 (75/75) | – |

CaMA's precision / recall: 0.98 / 0.94 (10 nodes), 0.94 / 0.91 (50), 0.97 / 0.91 (100), 0.95 / 0.88 (500). CaMA had the lowest mean SHD at every size, and it is the only method besides PACER and PACER-analytic that finished all 500-node runs. Runtime on the lab GPUs: 1–3 min per job up to 100 nodes, about 53 min at 500 nodes.

**Local check.** A 10-node example run (`CaMA/synthetic/example_run/`) reproduces the cluster results on a laptop CPU. It uses the cluster's copy of the first `e1_erdos` 10-node DAG for each noise model (`CaMA/synthetic/example_data/`). `run_cama.sh` runs both phases of CaMA with the sweep's settings (~2–6 min per noise model), and `run_baselines.sh` runs the seven baselines with the settings their cluster runs used. Each run passes if its SHD is within 2 of the cluster's SHD on the same DAG. Last CaMA run (2026-12-10): SHD 1 for linear (cluster 0; one extra edge, from CPU vs GPU arithmetic), 0 for ANM and 0 for NN (both the same as the cluster), so all three passed.

## Limits
We have developed a method for scalable causal discovery from large-scale interventional data. Our synthetic data demonstrates that our method reliably discovers the ground-truth causal graph in synthetic settings, but we do not have the proper validation for real-world settings with more complex noise distributions and sparse data. For example, our one-layer transformer may be too simple to model real-world settings. Additionally, our model requires single-node interventions for all the nodes, which can be unrealistic. These limitations are not specific to our causal discovery method; the gap between synthetic and real-world datasets has been well-established in causal discovery literature. Real-world settings also come with the challenge that we lack the proper validation metrics: there is no ground-truth graph to compare to and any metric is just an approximation. 

## Provenance
I wrote everything but the evidence. I had Claude fill in the evidence and read through to make that the section was correct. The scope and aim predates the course as well as the previous approaches that we tried. However, the current method and set of validation results was done this semester during this course. 

## What's next
I want to explore the potential applications of our method. While we would like to discover gene regulatory networks from real-world biological datsets, our limits largely prevent this application. Therefore, I would like to apply our method to interpret single-cell foundation models (scFMs): understanding what relationships they learn and whether these relationships make biological sense. This interpretation is important as scFMs are quite limited, often failing to beat simple baselines at the perturbation-prediction task. Therefore, it is crucial to determine what interactions these scFMs learn and whether these interactions are "correct".

---

## The repository: agent skills for running experiments

This repository is a simplified version of my research code for CaMA, packaged with three Claude Code
skills that automate the repetitive parts of running its experiments on shared GPU clusters.

### The project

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

### What's in this repo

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

### The skills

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

### What is left out, and why

- **The generated data and results** (about 300 GB of data); the scripts regenerate them.
- **The baselines' original code** (ENCO, PACER, DCDI); `CaMA/baselines/setup_external.sh` fetches it at the
  pinned commits. The wrappers that run it are included; the skills cover CaMA only.
- **Other experiments** (timing and interpretability runs).
- **Plotting.**

### Notes

- `CaMA/synthetic/RUNS.md` is an **example**: the runs are real, but its counts, GPUs, times and log
  names are illustrative.
- The scripts use my cluster folders (`/data/linjeffe/...`, `/home/linjeffe/...`) when they exist, and
  folders inside this repository otherwise, so they run elsewhere without changes.
- On the clusters, `run_common.sh` refuses to run on code older than commit `3a20e2c`
  (`ALLOW_OLD_CODE=1` overrides); this repository's copy of the model already includes that change.
- The 10-node example run (`CaMA/synthetic/example_run/`) has been run from this repository on a laptop CPU (results in
  `CaMA/synthetic/README.md`); the full sweep runs on the clusters.

### How AI was used

- **Session search:** Claude searched my past Claude Code sessions for tasks I asked for more than once.
  I chose which of those to turn into skills.
- **Skills:** I wrote the skill names and descriptions and set what each should and should not do;
  Claude drafted the step-by-step text, checked every rule against the launcher and model code, and
  revised it as I reviewed it section by section.
- **This repo:** Claude copied and trimmed the code from my research repository, wrote the example
  `RUNS.md`, and drafted this README. I reviewed and approved this README
- **How I checked:** I read over each SKILLS.md file to make sure that my specifications were properly described. I change some guidelines to fit my specifications such as what information should be printed back to me for each skill. 
