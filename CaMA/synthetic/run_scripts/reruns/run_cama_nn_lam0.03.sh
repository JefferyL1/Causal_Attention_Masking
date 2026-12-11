#!/bin/bash
# Rerun CaMA (our method) on every NN (nn_nn) dataset of the CLEAR synthetic sweep (10 / 50 / 100 nodes) with the lambda
# selected by the lambda sweep (../../../lambda_sweep: per-edge lambda = 0.03 for CaMA on nn_nn; the main runs used
# 0.01, and 0.004 at 10 nodes).
#
# What it runs: ../run_common.sh (the main sweep's settings: K=1, loss nll with the flow head on nn_nn, the per-size
# hidden / heads / epochs) with LAMBDA_SPARSE=<LAMBDA>, which sets Phase 2's --lambda_sparse at every node size.
# Phase 1 does not depend on lambda, so the main sweep's checkpoints are reused when they exist
# (P1_BASE = <experiments root>/synthetic/CaMA, i.e. <P1_BASE>/<graph>/shifted/pretrained/...; run_common.sh checks each
# checkpoint's args.json against the job, input file included). That is the case on uhler8, where the full sweep ran.
# Elsewhere Phase 1 runs (~1 min per job at <= 100 nodes) and is kept under <OUT_BASE>/pretrained_base.
# Requires a run_common.sh with the LAMBDA_SPARSE / P1_BASE overrides (checked below: an older one would silently use
# its built-in lambda).
#
# Output: $OUT_BASE/<graph>/shifted/graph_learning/data_p<N>_..._nn_nn/dag_<k>/   (metrics_log.json = done)
#   OUT_BASE default: <experiments root>/synthetic/reruns/cama_nn_lam0.03/CaMA, i.e.
#     uhler8 (has /data):  /data/linjeffe/CaMA/experiments/synthetic/reruns/cama_nn_lam0.03/CaMA
#     uhler10-12:          /home/linjeffe/projects/CaMA/experiments/synthetic/reruns/cama_nn_lam0.03/CaMA
#   kept apart from the main results in <experiments root>/synthetic/CaMA/.
# Resumable: finished runs are skipped, so rerun the same command after an interruption.
#
# Environment overrides:
#   LAMBDA=0.03   NODE_SIZES="10 50 100" ("10 50 100 500" adds 500 nodes: data only on uhler8)
#   GRAPHS="e1_erdos e2_erdos e4_erdos e1_sf e2_sf"   GPU_LIST (default: run_common.sh's, every GPU with >= 20 GB free)
#   OUT_BASE   P1_BASE   DATA_BASE   DRY_RUN=1   SCRIPTS_DIR (default: .. = synthetic/run_scripts)
# Usage:   GPU_LIST="0" nohup ./run_cama_nn_lam0.03.sh > cama_nn_lam0.03.log 2>&1 &        DRY_RUN=1 ./run_cama_nn_lam0.03.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
SCRIPTS_DIR="${SCRIPTS_DIR:-$HERE/..}"
RC="$SCRIPTS_DIR/run_common.sh"
[ -f "$RC" ] || { echo "run_common.sh not found in $SCRIPTS_DIR (set SCRIPTS_DIR)" >&2; exit 1; }
grep -q 'LAMBDA_SPARSE' "$RC" && grep -q 'P1_BASE' "$RC" \
    || { echo "$RC has no LAMBDA_SPARSE / P1_BASE override: it would ignore LAMBDA. Update it first." >&2; exit 1; }

LAMBDA="${LAMBDA:-0.03}"
python3 -c "import sys; assert float(sys.argv[1]) > 0" "$LAMBDA" 2> /dev/null || { echo "bad LAMBDA '$LAMBDA'" >&2; exit 1; }
TAG="cama_nn_lam$LAMBDA"
# Same defaults as run_common.sh: cluster folders if they exist, else CaMA/synthetic/experiments in this repository.
if [ -d /data/linjeffe/CaMA/synthetic ]; then EXP=/data/linjeffe/CaMA/experiments/synthetic
elif [ -d /home/linjeffe/projects/CaMA ]; then EXP=/home/linjeffe/projects/CaMA/experiments/synthetic
else EXP="$(cd "$HERE/../.." && pwd)/experiments"; fi
OUT_BASE="${OUT_BASE:-$EXP/reruns/$TAG/CaMA}"
MAIN_CAMA="$EXP/CaMA"
if [ -z "${P1_BASE:-}" ]; then
    if ls -d "$MAIN_CAMA"/*/shifted/pretrained > /dev/null 2>&1; then P1_BASE="$MAIN_CAMA"
    else P1_BASE="$(dirname "$OUT_BASE")/pretrained_base"; fi
fi
GRAPHS="${GRAPHS:-e1_erdos e2_erdos e4_erdos e1_sf e2_sf}"
NODE_SIZES="${NODE_SIZES:-10 50 100}"

echo "$(date '+%F %T') $(hostname -s)  CaMA, nn_nn, per-edge lambda $LAMBDA, sizes $NODE_SIZES, graphs $GRAPHS, GPUs ${GPU_LIST:-auto}"
echo "  output $OUT_BASE/<graph>/shifted/graph_learning/<data_name>/dag_<k>/"
echo "  Phase 1 checkpoints: $P1_BASE/<graph>/shifted/pretrained/"
# run_common.sh has its own OUT_ROOT / DATA_ROOT (single-graph overrides): make sure neither leaks in
env -u OUT_ROOT -u DATA_ROOT GRAPH_TAGS="$GRAPHS" NODE_SIZES="$NODE_SIZES" DATASETS=nn_nn INTERV=shifted \
    LAMBDA_SPARSE="$LAMBDA" OUT_BASE="$OUT_BASE" P1_BASE="$P1_BASE" bash "$RC"; rc=$?
echo "$(date '+%F %T') done (exit $rc). Results: $OUT_BASE"
exit $rc
