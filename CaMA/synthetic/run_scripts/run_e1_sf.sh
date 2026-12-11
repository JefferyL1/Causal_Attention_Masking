#!/bin/bash
# CLEAR causal-discovery sweep on the Barabasi-Albert scale-free data, 1 parent per new node (a tree)
# (../data_generation/generate_e1_sf.sh): linear_var_gaussian / anm_var_gaussian / nn_nn at 10 / 50 / 100 / 500 nodes,
# every dag_<k>_<INTERV>.npz (INTERV=shifted|knockout), Phase 1 + Phase 2, loss nll (LOSSES="nll mse" adds mse), K=1, same settings as
# iclr/experiments/synthetic/full_int. See run_common.sh for every setting and override.
# Usage (on the machine with the data, uhler8):   ./run_e1_sf.sh            DRY_RUN=1 ./run_e1_sf.sh

GRAPH_TAG=e1_sf

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_common.sh"
