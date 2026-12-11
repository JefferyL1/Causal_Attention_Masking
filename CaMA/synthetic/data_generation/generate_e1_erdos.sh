#!/bin/bash
# CLEAR synthetic data: Erdos-Renyi, expected degree 1 (~1 parent per node; same graph model as the earlier full_data sweep).
# linear_var_gaussian / anm_var_gaussian / nn_nn (standardized NN noise) at 10 / 50 / 100 / 500 nodes
# (10 / 5 / 5 / 5 DAGs), perfect interventions N(2, 1) (dag_<k>_shifted.npz) and N(0, 1) knockout (dag_<k>_knockout.npz) in e1_erdos/,
# --standardize. See generate_common.sh for every setting and override.
# Usage (on uhler8):   ./generate_e1_erdos.sh
#                      INTERVS=shifted ./generate_e1_erdos.sh   # shifted only (no knockout)
#                      NODE_SIZES="10" DAG_COUNTS="1" OUT_ROOT=/tmp/clear_smoke ./generate_e1_erdos.sh   # quick test

GRAPHS=e1_erdos

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/generate_common.sh"
