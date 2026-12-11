# Baselines

The seven methods CaMA is compared with in the results (`../synthetic/README.md`). One folder per method, each with a
`run_<method>.py` that

1. reads **our input**: one `dag_<k>_<INTERV>.npz` (`INTERV` = `shifted` or `knockout`; `adj_matrix [N,N]`,
   `data_obs [M,N]`, `data_int [N,K,N]`, the same file `../model/train_then_discover.py --graph_file` reads) and keeps
   exactly the rows CaMA trains on (`common.load_input`: seed 42, 5000 observational / 500 per regime);
2. converts them to the method's **own input format** (documented at the top of every script);
3. runs the **authors' implementation unchanged** (a pinned GitHub checkout, or the original R / PyPI package);
4. writes **our output format** to `--out_dir` (`common.save_result`):

| file | content |
|---|---|
| `edge_scores.npy` | `[N,N]` float32, `score[i,j]` = evidence for i → j (methods without scores: = binary) |
| `binary_adjacency.npy` | `[N,N]` bool, the predicted graph, `[i,j]` = i → j |
| `args.json` | every argument, plus the external commit / package version used |
| `timing.json` | `train_seconds` (the method's fit), `total_seconds`, what was timed, device |
| `metrics_log.json` | `[metrics]`: TP/FP/FN/SHD/reverse/precision/recall (`../model/metrics.py`, the same as CaMA's), AUROC/AUPRC, skeleton AUROC/AUPRC, orientation accuracy, top-k metrics. Written last = done marker |

## Methods

| Results label | folder / `run_all.sh` method | original implementation | env (`../../setup_envs.sh`) | device |
|---|---|---|---|---|
| ENCO | `enco/` · `enco` | `phlippe/ENCO` @7029244 | `cama` | GPU or CPU |
| PACER | `pacer/` · `pacer` | `mlbio-epfl/PACER` @ce2bf44 | `cama_pacer` | GPU or CPU (JAX) |
| PACER-analytic | `pacer/` · `pacer_analytic` (`--fit_analytic`) | `mlbio-epfl/PACER` @ce2bf44 | `cama_pacer` | GPU or CPU (JAX) |
| DCDI | `dcdi/` · `dcdi` | `slachapelle/dcdi` @594d328 (DCDI-G; DCDI-DSF on NN data) | `cama_baselines` | CPU |
| GIES | `gies/` · `gies` | R `pcalg::gies` 2.7.12 | `cama_baselines` + `cama_r` | CPU |
| IGSP (Gaussian tests) | `igsp/` · `igsp_gaussian` | `causaldag` 0.1a163 (uhlerlab), partial-correlation tests | `cama_baselines` | CPU |
| IGSP (RCIT) | `igsp/` · `igsp` (`--ci_test rcit`) | `causaldag` 0.1a163, RCIT tests (`causal-learn`) | `cama_baselines` | CPU |

The envs pin the versions of the cluster envs the reported runs used (`causal_baselines`, `pacer`, `grn_transform`,
`r_baselines`); `run_all.sh` uses those cluster envs where they exist. Notes on the conversions:

- **GIES** returns an interventional essential graph; undirected edges count in both directions in
  `binary_adjacency.npy`. `--output repr` uses pcalg's DAG representative instead (both are saved).
- **IGSP** and **GIES** produce no edge scores; for them `edge_scores` = the binary graph.
- `run_all.sh igsp` uses Gaussian tests on linear data and RCIT on ANM / NN; the reported "IGSP (RCIT)" row also
  reran linear with RCIT (`EXTRA_ARGS="--ci_test rcit"`).

## Evaluation protocol

The same for every method, and for CaMA:

1. **Same data.** `common.load_input` keeps the rows CaMA trains on (seed 42, 5000 observational rows, 500 per
   regime, every node intervened). Every method gets the same DAGs (10 at 10 nodes, 5 at 50 / 100 / 500).
2. **No tuning against the truth.** Methods use the authors' defaults, except the sparsity λ of ENCO, PACER and
   PACER-analytic, chosen by the same held-out λ sweep as CaMA's (below). CaMA's result is its last epoch, not its
   best.
3. **Same metrics.** `../model/metrics.py` for SHD / precision / recall, applied identically. SHD is pair-level, so
   a reversed or undirected edge costs 1.
4. **Same time budget.** `run_all.sh` gives each run `JOB_TIMEOUT` (6 h by default). A run that exceeds it is
   recorded as `timeout` in `status.json`, and larger sizes of that method are recorded as `cancelled`. Failures are
   recorded too, so non-scaling shows up as a result instead of a missing cell.

**Selected λ** (per edge; PACER's `--lambd` = λ · N(N−1)/2). `run_all.sh` defaults to 0.004 at 10 nodes and 0.01
otherwise; the reported results used these, via `EXTRA_ARGS` (e.g. `EXTRA_ARGS="--lambd 1.35"` for PACER at 10 nodes):

| Method | Linear | ANM | NN |
|---|---|---|---|
| ENCO | 0.01 (0.004 at 10 nodes) | 0.01 (0.004 at 10 nodes) | 0.03 |
| PACER | 0.03 | 0.03 | 0.03 |
| PACER-analytic | 0.03 | 0.01 (0.004 at 10 nodes) | 0.1 |

## Setup and use

```bash
../../setup_envs.sh          # conda envs cama, cama_baselines, cama_pacer, cama_r (pinned versions)
./setup_external.sh          # ENCO, PACER, DCDI at the pinned commits -> external/
```

One run (any OS):
```bash
F=../synthetic/example_data/e1_erdos/data_p10_e10_n10000_linear_var_gaussian/dag_1_shifted.npz
P=$(conda info --base)/envs
$P/cama/bin/python           enco/run_enco.py   --graph_file $F --out_dir /tmp/enco  --enco_repo external/ENCO --hidden_size 64 --lambda_sparse 0.004
$P/cama_pacer/bin/python     pacer/run_pacer.py --graph_file $F --out_dir /tmp/pacer --pacer_repo external/PACER --n_steps 5000 --lambd 1.35 --hdim 64
$P/cama_baselines/bin/python igsp/run_igsp.py   --graph_file $F --out_dir /tmp/igsp  --ci_test gaussian
$P/cama_baselines/bin/python gies/run_gies.py   --graph_file $F --out_dir /tmp/gies  --rscript $P/cama_r/bin/Rscript
```
`../synthetic/example_run/run_baselines.sh` runs all seven this way on 10 nodes (`run_cama.sh` there runs CaMA) and
checks them against the cluster's runs of the same DAG.

The whole sweep (Linux; one queue per method, smallest graphs first, resumable):
```bash
GRAPHS="e1_erdos e2_erdos e4_erdos e1_sf e2_sf" GPU_LIST="0 1 2 3" ./run_all.sh enco
GRAPHS="e1_erdos e2_erdos e4_erdos e1_sf e2_sf" GPU_LIST="0 0 0 0" ./run_all.sh gies    # CPU method: 4 parallel jobs
DRY_RUN=1 GRAPHS=e1_erdos ./run_all.sh pacer
```
Inputs: `<DATA_BASE>/<graph>/data_p<N>_..._<dataset>/dag_<k>_<INTERV>.npz`; outputs:
`<OUT_BASE>/<method>/<graph>/<INTERV>/<data>/dag_<k>/`, next to CaMA's `<OUT_BASE>/CaMA/...`. By default these are
`../synthetic/data` and `../synthetic/experiments` (the cluster folders on the lab machines).
