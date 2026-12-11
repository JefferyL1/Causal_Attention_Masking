#!/bin/bash
# Shared by run_cama.sh and run_baselines.sh (sourced, not run). Sets paths and interpreters, and defines run_all,
# which runs each method on each example dataset and checks its SHD against the cluster's run of the same DAG.
#
# Data:  ../example_data/e1_erdos/data_p10_e10_n10000_<noise>/dag_1_shifted.npz   (the cluster's copy of DAG 1 of the
#        10-node Erdos-Renyi degree-1 graph, one per noise model) and ../example_data/reference_results.json (each
#        method's settings, SHD on this DAG, and reported 10-DAG mean +/- sd, from the cluster runs).
# Check: PASS if a method's SHD is within 2 of the cluster's SHD on this DAG.
# Output: results/<method>/<noise>/ (run.log, metrics_log.json, args.json), results/summary_<script>.txt

set -uo pipefail

EX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMA_DIR="$(cd "$EX_DIR/../.." && pwd)"                 # CaMA/
DATA_DIR="$(cd "$EX_DIR/../example_data" && pwd)"
REF_JSON="$DATA_DIR/reference_results.json"
BL="$CAMA_DIR/baselines"; EXT="${EXTERNAL_ROOT:-$BL/external}"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
env_py() { [ -x "$CONDA_BASE/envs/$1/bin/python" ] && echo "$CONDA_BASE/envs/$1/bin/python" || echo python3; }
PY_CAMA="${PY_CAMA:-$(env_py cama)}"                    # CaMA, ENCO, and the SHD check
PY_BASELINES="${PY_BASELINES:-$(env_py cama_baselines)}" # IGSP, DCDI, GIES
PY_PACER="${PY_PACER:-$(env_py cama_pacer)}"
RSCRIPT="${RSCRIPT:-$CONDA_BASE/envs/cama_r/bin/Rscript}"
OUT="${OUT:-$EX_DIR/results}"
DATASETS="${DATASETS:-linear_var_gaussian anm_var_gaussian nn_nn}"
FORCE="${FORCE:-0}"

input_of() { echo "$DATA_DIR/e1_erdos/data_p10_e10_n10000_$1/dag_1_shifted.npz"; }
cama_lambda() { case "$1" in nn_nn) echo 0.03 ;; *) echo 0.004 ;; esac; }   # also ENCO's

check_python() {  # <python>: fail early if the env is missing its packages
    "$1" -c "import torch, numpy, scipy, sklearn, networkx, pandas" 2>/dev/null \
        || { echo "$1 cannot import torch/numpy/scipy/sklearn/networkx/pandas: run ../../../setup_envs.sh or set PY_CAMA" >&2; exit 1; }
}

# run_all <summary name> <methods...>: calls run_method <method> <dataset> <out dir> <input npz> (defined by the
# caller) for each method and dataset, one at a time, then checks the result. Finished runs are skipped (FORCE=1 reruns).
run_all() {
    local name="$1"; shift
    local summary="$OUT/summary_$name.txt" fail=0 m ds o f t0
    mkdir -p "$OUT"; : > "$summary"
    echo "datasets: $DATASETS   output: $OUT"
    for m in "$@"; do
        for ds in $DATASETS; do
            case "$ds" in linear_var_gaussian|anm_var_gaussian|nn_nn) ;; *) echo "unknown dataset $ds" >&2; exit 1 ;; esac
            o="$OUT/$m/$ds"; f="$(input_of "$ds")"
            [ -f "$f" ] || { echo "  FAIL  $m $ds: no input $f" | tee -a "$summary"; fail=1; continue; }
            if [ "$FORCE" = 1 ] || [ ! -s "$o/metrics_log.json" ]; then
                rm -rf "$o"; mkdir -p "$o"
                echo "  ...   $m $ds (log: $o/run.log)"
                t0=$(date +%s)
                if ! run_method "$m" "$ds" "$o" "$f"; then
                    echo "  FAIL  $m $ds: run failed, see $o/run.log" | tee -a "$summary"; fail=1; continue
                fi
                echo "$(( $(date +%s) - t0 ))" > "$o/seconds.txt"
            fi
            "$PY_CAMA" - "$o" "$REF_JSON" "$m" "$ds" <<'PY' | tee -a "$summary"
import json, os, sys
o, ref_path, m, ds = sys.argv[1:5]
got = json.load(open(os.path.join(o, "metrics_log.json")))[-1]
ref = json.load(open(ref_path))["methods"][m][ds]
r1, r10 = ref["dag1"], ref["ten_dags"]
ok = abs(got["SHD"] - r1["SHD"]) <= 2
args = json.load(open(os.path.join(o, "args.json"))) if os.path.exists(os.path.join(o, "args.json")) else {}
mism = [f"{k}={args.get(k)!r} (cluster {v!r})" for k, v in r1["args"].items() if k in args and args[k] != v]
sp = os.path.join(o, "seconds.txt")
secs = open(sp).read().strip() if os.path.exists(sp) else "?"
match = "same as cluster" if got["SHD"] == r1["SHD"] else f"cluster {r1['SHD']}"
if args.get("backend") == "python":
    match += "; Python GIES, cluster used R pcalg"
print(f"  {'PASS' if ok else 'FAIL'}  {m:15s} {ds:20s} SHD {got['SHD']:<3d} ({match}; FP {got['FP']} FN {got['FN']})"
      f"   10-DAG reported {r10['SHD_mean']:g} +/- {r10['SHD_sd']:.2g}   {secs}s"
      + (f"\n        args differ from the cluster run: {'; '.join(mism)}" if mism else ""))
sys.exit(0 if ok else 1)
PY
            [ "${PIPESTATUS[0]}" = 0 ] || fail=1
        done
    done
    echo; echo "summary: $summary"
    if [ "$fail" = 0 ]; then echo "ALL PASSED"; else echo "SOME FAILED (see above)"; fi
    return "$fail"
}
