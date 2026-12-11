# CaMA on synthetic data: setup and reproduction

Everything needed to regenerate the synthetic benchmark, rerun CaMA on it, and check the result. Commands are
run from this folder (`CaMA/synthetic/`) unless noted.

## Results so far (full interventions)

**Metric.** Structural Hamming distance (SHD) between the learned and the true DAG, pair-level: each unordered
pair of nodes costs 1 if its predicted state (no edge, i→j, j→i, both) differs from the truth, so a reversed
edge costs 1 (`CaMA/model/metrics.py`, `compute_directed_metrics`). Lower is better. Also reported: precision and
recall of directed edges. The learned graph is the last graph epoch's edges with γ > 0 and θ > 0
(`metrics_log.json`, last entry).

**Data.** Simulated with the DCDI generator (`data_generation/`):
- 5 graph types: Erdős–Rényi with expected degree 1, 2, 4 (`e1_erdos`, `e2_erdos`, `e4_erdos`) and Barabási–Albert
  scale-free with 1 or 2 parents per new node (`e1_sf`, `e2_sf`).
- 3 noise models: linear Gaussian (`linear_var_gaussian`), additive nonlinear (GP) (`anm_var_gaussian`), neural
  network mechanism with neural network noise (`nn_nn`).
- 10 / 50 / 100 / 500 nodes, with 10 / 5 / 5 / 5 DAGs each; 1000 × nodes samples.
- Perfect interventions on every node, one at a time: the target is set to N(2, 1) (`shifted`, used for these
  results) or N(0, 1) (`knockout`). Every variable is standardized with the observational mean and SD.
- In total 5 graphs × 3 noise models × (10 + 5 + 5 + 5) DAGs = 375 datasets.

**What it is compared against.** ENCO, PACER, PACER-analytic, DCDI, GIES, IGSP (Gaussian CI tests) and IGSP
(RCIT), on the same 375 datasets, each with its sparsity λ chosen by the same λ sweep (50 nodes, held-out seed)
and a 6-hour limit per run. The wrappers and their settings are in `../baselines/` (see its README).

**Runs so far.** All 375 CaMA runs are done. Mean SHD per node size, averaged over the 5 graphs × 3 noise
models (in parentheses: runs finished / attempted; a missing value means the method did not finish within 6 h
or ran out of memory at that size):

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

CaMA's precision / recall: 0.98 / 0.94 (10 nodes), 0.94 / 0.91 (50), 0.97 / 0.91 (100), 0.95 / 0.88 (500).

λ used by CaMA: 0.01 for linear and ANM (0.004 at 10 nodes), 0.03 for NN (the λ sweep's choice; the NN runs
were rerun at 0.03 with `run_scripts/reruns/run_cama_nn_lam0.03.sh`, which is the latest result). Also run:
partial interventions (25 / 50 / 75 % of nodes intervened, 50 and 100 nodes); not summarized here.

## Setup

1. **Conda environments**, pinned to the versions the cluster runs used (`../../envs/*.txt`):
   ```bash
   ../../setup_envs.sh              # cama (data, CaMA, ENCO), cama_baselines (IGSP, DCDI, GIES),
                                    # cama_pacer (PACER), cama_r (R 4.3.3 + pcalg for GIES)
   ../baselines/setup_external.sh   # ENCO, PACER, DCDI source at the pinned commits
   ```
   Use a CUDA build of torch for the full sweep. The example run (`example_run/`) runs on CPU.
2. **For the full sweep only:** Linux with bash ≥ 4.3, `flock` and `nvidia-smi` (the launchers use them), and
   at least 20 GB free on each GPU for 500 nodes. The example run needs none of these and also runs on macOS.

No paths need changing: data goes to `data/`, results to `experiments/` (both inside this folder). On the lab
clusters the scripts use the cluster folders instead. Override with `OUT_ROOT=` (data generation) and
`DATA_BASE=` / `OUT_BASE=` (runs).

## Quick check: 10-node example run (laptop CPU)

`example_run/` runs the methods on a small example, `example_data/`: the cluster's copy of DAG 1 of the 10-node
`e1_erdos` graph for each noise model (2.3 MB, with its `provenance.json`), plus `reference_results.json` (each
method's settings on this DAG as its cluster run recorded them, its SHD, and the reported 10-DAG mean ± SD).

```bash
cd example_run
./run_cama.sh                                         # CaMA on all three noise models (~2-6 min each)
./run_baselines.sh                                    # the seven baselines (a few hours, mostly PACER)
METHODS="igsp_gaussian gies" ./run_baselines.sh       # some baselines
DATASETS=linear_var_gaussian ./run_cama.sh            # one noise model
```

Each method runs with the settings its cluster run used, one run at a time (several in parallel can exhaust a
laptop's memory). A run PASSES if its SHD is within 2 of the cluster's SHD on the same DAG. Results go to
`example_run/results/<method>/<noise>/`, with a summary in `results/summary_cama.txt` or
`results/summary_baselines.txt`; exit code 0 means every run passed. Finished runs are skipped (`FORCE=1` reruns).

**Does the generated data match the cluster's?** With the `cama` env (the cluster's data-generation versions:
numpy 2.4.2, scipy 1.17.1, scikit-learn 1.8.0, torch 2.10.0) and 2 BLAS threads, on an Apple-silicon Mac:

| Noise model | Graph | Observational data | Interventional data |
|---|---|---|---|
| linear | identical | identical | identical |
| NN | identical | max abs. difference 1.3e-4 (float32 rounding) | max abs. difference 9.8e-5 |
| ANM | identical | correlation 0.999997, max abs. difference 0.039 | correlation 0.9994, max abs. difference 0.87 |

The ANM mechanism fits Gaussian processes, whose linear algebra (OpenBLAS) rounds differently on ARM than on the
cluster's x86 CPUs, so ANM data is close but not bit-identical off the cluster. This is why the example run uses the
cluster's data. (To regenerate it: `NODE_SIZES=10 DAG_COUNTS=1 OUT_ROOT=<dir> data_generation/generate_e1_erdos.sh`.)

Last example run (2026-12-10, MacBook CPU), SHD on DAG 1 vs the cluster's SHD on the same DAG:

| Method | Linear | ANM | NN | Time each |
|---|---|---|---|---|
| CaMA (`run_cama.sh`) | 1 (cluster 0) | 0 (= cluster) | 0 (= cluster) | ~2 min |
| IGSP (Gaussian tests) | 0 (= cluster) | 1 (= cluster) | 14 (= cluster) | seconds |
| IGSP (RCIT) | 1 (= cluster) | 0 (= cluster) | 7 (= cluster) | < 20 s |
| GIES | 0 (= cluster) | 4 (cluster 3) | 14 (cluster 15) | seconds; Python port, the cluster used R pcalg* |
| DCDI | 1 (= cluster) | 1 (= cluster) | not run | 5-7 min (earlier run) |
| PACER | 0 (= cluster) | 1 (= cluster) | not run | 23-100 min (earlier run) |
| ENCO, PACER-analytic | not run | not run | not run | |

\* `../../setup_envs.sh cama_r` builds R 4.3.3 + pcalg 2.7.12 (compiles from source; needs ~1.5 GB of disk);
without it `run_baselines.sh` uses the Python port and says so.

All 19 completed runs passed; 16 match the cluster exactly. CaMA's one extra edge on linear is CPU vs GPU
arithmetic. Rows marked "earlier run" are from the smoke test this example run replaced, on the same data and
settings.

## Reproducing the full results

**1. Generate the data** (CPU; about 300 GB for everything; resumable):
```bash
data_generation/generate_all.sh                 # all 5 graphs, both intervention types, 120 jobs
DRY_RUN=1 data_generation/generate_all.sh       # list the jobs first
data_generation/generate_e1_erdos.sh            # one graph type
NODE_SIZES="10 50" DAG_COUNTS="10 5" data_generation/generate_all.sh   # smaller sizes only
```

**2. Run CaMA** (GPU; resumable, so rerun the same command after an interruption):
```bash
GPU_LIST="0 1 2 3" run_scripts/run_all.sh                       # all graphs, all sizes, linear/ANM/NN at the default λ
GPU_LIST="0 1 2 3" run_scripts/run_e1_erdos.sh                  # one graph type
DRY_RUN=1 run_scripts/run_e1_erdos.sh                           # list the jobs and print the first commands
```

**The one command for the latest result** (CaMA on NN data at the selected λ = 0.03; it pretrains Phase 1 first
if no main-sweep checkpoints exist):
```bash
GPU_LIST="0 1 2 3" NODE_SIZES="10 50 100 500" run_scripts/reruns/run_cama_nn_lam0.03.sh
```

Results: `experiments/CaMA/<graph>/shifted/graph_learning/<dataset>/dag_<k>/metrics_log.json` (last entry =
final SHD, precision, recall) for the main sweep, and `experiments/reruns/cama_nn_lam0.03/CaMA/...` for the NN
rerun. Each output root also has `job_times.csv` (runtime per job) and `code_version.txt` (data folder and code
version per launch). Runtimes on the lab GPUs: 1–3 min per job up to 100 nodes, about 53 min at 500 nodes.

## Files

```
data_generation/
  generate_all.sh, generate_<graph>.sh   sweep wrappers (one per graph type, or all at once)
  generate_common.sh                     the sweep: graphs, noise models, sizes, seeds, interventions
  code/                                  the generator (DCDI-based): generate_data.py, dag_generator.py,
                                         causal_mechanisms.py, regenerate_dag.py (rebuild a DAG and check checksums)
  turn_into_enco_data.py                 converts to the dag_<k>_shifted.npz / dag_<k>_knockout.npz inputs
run_scripts/
  run_all.sh, run_<graph>.sh             CaMA sweep wrappers
  run_common.sh                          the launcher: per-size settings, GPU queue, resumable, records runtimes
  reruns/run_cama_nn_lam0.03.sh          NN rerun at λ 0.03, reusing Phase 1 checkpoints
example_data/                            the cluster's 10-node DAG 1 data + reference_results.json
example_run/                             run_cama.sh, run_baselines.sh: run on example_data, check vs the cluster
RUNS.md                                  example run record (illustrative numbers)
```
