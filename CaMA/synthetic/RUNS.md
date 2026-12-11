# CaMA synthetic experiments — runs, machines and output paths

> **Example file.** This shows the structure the tracking-experiments skill maintains. The runs are
> real CaMA runs from this project, but the counts, GPUs, times and log names are illustrative, not a
> live record of the clusters.

Snapshot of 2026-11-15 10:30 (uhler8 clock). Times are each machine's own clock (uhler10–12 run ~30–45 min
behind uhler8).

**Experiments root**
- uhler8 (has `/data`): `/data/linjeffe/CaMA/experiments/synthetic`; data `/data/linjeffe/CaMA/synthetic`
- uhler10–12 (no `/data`): `/home/linjeffe/projects/CaMA/experiments/synthetic`; data `/home/linjeffe/projects/CaMA/data/synthetic`

Below, `<root>` means the experiments root of the machine named in that entry.
Code lives in `~/modules/GRNTransformer/iclr/CLEAR_experiments/` on each machine.

## Selected λ (from the λ sweep)

Per-edge λ for CaMA, chosen by lowest SHD / true edges on held-out data (see the λ sweep entry below).

| Linear | ANM | NN |
|---|---|---|
| 0.01 | 0.01 | 0.03 |

## CaMA runs

### Running

#### NN at λ 0.03, 500 nodes
- **Purpose:** finish the NN λ 0.03 rerun at 500 nodes, so every NN size uses the λ picked by the λ sweep.
  Reuses the main sweep's Phase 1 checkpoints, since Phase 1 does not depend on λ.
- **Status:** running — 18/25 done, 0 failed, 3 running (as of 2026-11-15 10:30, uhler8)
- **Host · GPUs:** uhler8 · 1, 2, 3
- **Launcher:** `reruns/run_cama_nn_lam0.03.sh` with `NODE_SIZES=500`, `GPU_LIST="1 2 3"`; log
  `<root>/reruns/cama_nn_lam0.03/CaMA/logs/launch.20261114_0910.log`
- **Data:** uhler8 `/data/linjeffe/CaMA/synthetic` (e1/e2/e4 Erdős–Rényi, e1/e2 scale-free; `nn_nn`;
  500 nodes; shifted; 100 % intervened)
- **Output:** uhler8 `<root>/reruns/cama_nn_lam0.03/CaMA/<graph>/shifted/` (Phase 2 folder
  `graph_learning/`; Phase 1 reused from `<root>/CaMA`)
- **Time:** started 2026-11-14 09:10 (uhler8); ETA 2026-11-15 18:00–20:00 (uhler8)
- **Copies:** none

### History

#### NN at λ 0.03, 10–100 nodes
- **Purpose:** rerun NN at the λ picked by the λ sweep (0.03 instead of the main sweep's 0.01), reusing
  the main sweep's Phase 1 checkpoints.
- **Status:** done — 100/100 done, 0 failed (as of 2026-11-13 21:40, uhler11)
- **Host · GPUs:** uhler11 · 0, 1, 2, 3
- **Launcher:** `reruns/run_cama_nn_lam0.03.sh` (defaults: 5 graphs, 10 / 50 / 100 nodes); log
  `<root>/reruns/cama_nn_lam0.03/CaMA/logs/launch.20261112_1530.log`
- **Data:** uhler11 `/home/linjeffe/projects/CaMA/data/synthetic` (5 graphs; `nn_nn`; 10 / 50 / 100 nodes;
  shifted; 100 % intervened)
- **Output:** uhler11 `<root>/reruns/cama_nn_lam0.03/CaMA/<graph>/shifted/` (Phase 2 folder
  `graph_learning/`; Phase 1 reused from `<root>/CaMA`)
- **Time:** started 2026-11-12 15:30; finished 2026-11-13 21:40 (≈ 30 h) (uhler11)
- **Copies:** uhler8 `/data/linjeffe/CaMA/experiments/synthetic/reruns/cama_nn_lam0.03/CaMA/` (no `.pt`)

#### NN partial intervention at λ 0.03, 50 / 100 nodes
- **Purpose:** test how CaMA degrades when only 25 / 50 / 75 % of the nodes are intervened on, at the NN λ.
- **Status:** done — 150/150 done, 0 failed (as of 2026-11-14 08:00, uhler8)
- **Host · GPUs:** uhler8 · 5, 6, 7
- **Launcher:** `run_<graph>.sh` per graph with `PARTIAL_INTERV_FRAC` 0.25 / 0.5 / 0.75, `DATASETS=nn_nn`,
  `NODE_SIZES="50 100"`, `LAMBDA_SPARSE=0.03`; log
  `<root>/reruns_partial/cama_nn_lam0.03/logs/launch.20261113_1100.log`
- **Data:** uhler8 `/data/linjeffe/CaMA/synthetic` (5 graphs; `nn_nn`; 50 / 100 nodes; shifted;
  25 / 50 / 75 % intervened)
- **Output:** uhler8 `<root>/reruns_partial/cama_nn_lam0.03/CaMA/<graph>/shifted_int<pct>/` (Phase 2
  folder `graph_learning/`)
- **Time:** started 2026-11-13 11:00; finished 2026-11-14 08:00 (≈ 21 h) (uhler8)
- **Copies:** none

#### Main sweep, Erdős–Rényi degree 1 (`e1_erdos`)
- **Purpose:** the main full-intervention benchmark for CaMA on sparse random graphs, at the default λ
  (0.01, 0.004 at 10 nodes).
- **Status:** done — 75/75 done, 0 failed (as of 2026-11-08 06:20, uhler8)
- **Host · GPUs:** uhler8 · 0–7
- **Launcher:** `run_e1_erdos.sh` (defaults); log `<root>/CaMA/logs/launch.20261106_2200.log`
- **Data:** uhler8 `/data/linjeffe/CaMA/synthetic/e1_erdos` (`linear_var_gaussian`, `anm_var_gaussian`,
  `nn_nn`; 10 / 50 / 100 / 500 nodes; shifted; 100 % intervened)
- **Output:** uhler8 `<root>/CaMA/e1_erdos/shifted/` (Phase 2 folder `graph_learning/`)
- **Time:** started 2026-11-06 22:00; finished 2026-11-08 06:20 (≈ 32 h) (uhler8)
- **Copies:** none

#### λ sweep, 50 nodes
- **Purpose:** pick λ per noise type on held-out data (50 nodes, `e2_erdos`, a different seed from the
  evaluation data), before the main comparisons.
- **Status:** done — 45/45 done, 0 failed (as of 2026-11-05 19:00, uhler12)
- **Host · GPUs:** uhler12 · 0–3
- **Launcher:** λ-sweep launcher, one output folder per λ; log
  `~/projects/CaMA/lambda_sweep/logs/launch.20261105_0900.log`
- **Data:** uhler12 `~/projects/CaMA/lambda_sweep/data` (`e2_erdos`; 3 noise types; 50 nodes; 3 DAGs each)
- **Output:** uhler12 `~/projects/CaMA/lambda_sweep/results/lam_<λ>/CaMA/` (outside `<root>`: added by
  hand, a refresh does not find it)
- **Time:** started 2026-11-05 09:00; finished 2026-11-05 19:00 (≈ 10 h) (uhler12)
- **Copies:** uhler8 `/data/linjeffe/CaMA/experiments/ablations/lambda_sweep/` (no `.pt`)
