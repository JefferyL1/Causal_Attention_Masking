#!/bin/bash
# CLEAR causal-discovery sweep on every graph setting (e1_erdos e2_erdos e4_erdos e1_sf e2_sf), in size passes so every
# small graph finishes before any 500-node job starts. Each pass is ONE pooled queue over all the graphs
# (run_common.sh with GRAPH_TAGS): a GPU that finishes a job takes the next one from any graph, so no GPU idles while
# one graph's last job finishes.
#   pass 1: NODE_SIZES="10 50 100"   all graphs, one queue
#   pass 2: NODE_SIZES="500"         all graphs, one queue
# Every override of run_common.sh is passed through (INTERV, LOSSES, GPU_LIST, DRY_RUN, ...); SIZE_PASSES changes the
# passes (separated by "|"). Results / skipping / outputs are exactly as for the per-graph wrappers (run_<graph>.sh).
# Usage (on uhler8):   INTERV=shifted nohup ./run_all.sh > run_all_shifted.log 2>&1 &        DRY_RUN=1 ./run_all.sh
#                      GRAPHS="e2_erdos e1_sf" ./run_all.sh              # a subset
#                      SIZE_PASSES="500" ./run_all.sh                     # only the 500-node pass

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IFS='|' read -r -a PASSES <<< "${SIZE_PASSES:-10 50 100|500}"
GRAPH_LIST="${GRAPHS:-e1_erdos e2_erdos e4_erdos e1_sf e2_sf}"
rc=0
for sizes in "${PASSES[@]}"; do
    echo "################ $(date '+%F %T') nodes: $sizes  graphs: $GRAPH_LIST  (${INTERV:-shifted}) ################"
    GRAPH_TAGS="$GRAPH_LIST" NODE_SIZES="$sizes" bash "$HERE/run_common.sh" || rc=1
done
echo "$(date '+%F %T') all graphs done (exit $rc)"
exit $rc
