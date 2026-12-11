#!/bin/bash
# CLEAR synthetic data, every setting in one shared job pool (the way to run it on uhler8):
#   graphs        e1_erdos e2_erdos e4_erdos (Erdos-Renyi, expected degree 1 / 2 / 4)
#                 e1_sf e2_sf                (Barabasi-Albert, 1 / 2 parents per new node, preferential-attachment power 1)
#   interventions shifted N(2, 1) (dag_<k>_shifted.npz) and knockout N(0, 1) (dag_<k>_knockout.npz), side by side in
#                 <graph>/<dataset folder>/, on the SAME DAGs, mechanisms and observational data
#   datasets      linear_var_gaussian / anm_var_gaussian / nn_nn at 10 / 50 / 100 / 500 nodes (10 / 5 / 5 / 5 DAGs)
# 5 graphs x 3 datasets x (3 sizes + 5 single-DAG 500-node jobs) = 120 jobs (each writes both interventions). See generate_common.sh for every setting and override.
# Usage (on uhler8):   DRY_RUN=1 ./generate_all.sh                  # list the jobs
#                      nohup ./generate_all.sh > generate_all.log 2>&1 &
#                      MAX_JOBS=48 MAX_BIG_JOBS=6 ./generate_all.sh  # tune to the free CPUs / memory
#                      GRAPHS="e2_erdos e1_sf" ./generate_all.sh     # a subset

GRAPHS="${GRAPHS:-e1_erdos e2_erdos e4_erdos e1_sf e2_sf}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/generate_common.sh"
