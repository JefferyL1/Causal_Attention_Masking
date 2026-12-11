#!/bin/bash
# Run the seven baselines on the 10-node example data (../example_data: DAG 1 of e1_erdos, linear / ANM / NN) on a
# laptop CPU, with the flags each cluster run recorded (../example_data/reference_results.json), and check each SHD
# against the cluster's run of the same DAG (PASS if within 2). Runs one at a time: several in parallel can exhaust a
# laptop's memory.
#
#   igsp_gaussian   IGSP, partial-correlation CI tests                       seconds
#   igsp_rcit       IGSP, RCIT CI tests                                      < 1 min
#   gies            pcalg GIES (BIC); without R, the Python port (labelled)  seconds
#   dcdi            DCDI-G (DSF on NN), reg_coeff 0.5, float64, 4 threads    ~5-7 min each
#   enco            hidden 64, lambda 0.004, NN 0.03 with the flow head
#   pacer_analytic  5000 steps, per-edge lambda 0.03 / 0.004 / 0.1 for linear / ANM / NN
#   pacer           hdim 64, 5000 steps, per-edge lambda 0.03 (--lambd 1.35)  slow on CPU (20-100 min each)
#
# Usage:   ./run_baselines.sh                                         all seven, fastest first (a few hours, mostly PACER)
#          METHODS="igsp_gaussian gies" ./run_baselines.sh            some baselines
#          METHODS=dcdi DATASETS=linear_var_gaussian ./run_baselines.sh
# Setup:   ../../../setup_envs.sh (conda envs cama, cama_baselines, cama_pacer; cama_r for R GIES) and
#          ../../baselines/setup_external.sh (ENCO / PACER / DCDI code).
#          Interpreters: PY_CAMA (ENCO)  PY_BASELINES (IGSP, DCDI, GIES)  PY_PACER  RSCRIPT
# Other:   OUT (default results/)  FORCE=1 (rerun finished runs)
# Output:  results/<method>/<noise>/ (run.log, metrics_log.json), results/summary_baselines.txt. Exit 0 = all passed.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
METHODS="${METHODS:-igsp_gaussian igsp_rcit gies dcdi enco pacer_analytic pacer}"
check_python "$PY_CAMA"
echo "Baselines example run | methods: $METHODS"
echo "  python: cama $PY_CAMA | baselines $PY_BASELINES | pacer $PY_PACER | R $RSCRIPT"

pacer_analytic_lambd() { case "$1" in linear_var_gaussian) echo 1.35 ;; anm_var_gaussian) echo 0.18 ;; nn_nn) echo 4.5 ;; esac; }

run_method() {  # <method> <dataset> <out dir> <input npz>; output in <out dir>/run.log
    local m="$1" ds="$2" o="$3" f="$4" flow=""
    [ "$ds" = nn_nn ] && flow="--use_flow_model"
    case "$m" in
        enco)
            # shellcheck disable=SC2086
            "$PY_CAMA" -u "$BL/enco/run_enco.py" --graph_file "$f" --out_dir "$o" --enco_repo "$EXT/ENCO" \
                --hidden_size 64 --lambda_sparse "$(cama_lambda "$ds")" $flow > "$o/run.log" 2>&1 ;;
        pacer)
            "$PY_PACER" -u "$BL/pacer/run_pacer.py" --graph_file "$f" --out_dir "$o" --pacer_repo "$EXT/PACER" \
                --n_steps 5000 --lambd 1.35 --hdim 64 > "$o/run.log" 2>&1 ;;
        pacer_analytic)
            "$PY_PACER" -u "$BL/pacer/run_pacer.py" --graph_file "$f" --out_dir "$o" --pacer_repo "$EXT/PACER" \
                --n_steps 5000 --lambd "$(pacer_analytic_lambd "$ds")" --fit_analytic > "$o/run.log" 2>&1 ;;
        dcdi)
            # shellcheck disable=SC2086
            "$PY_BASELINES" -u "$BL/dcdi/run_dcdi.py" --graph_file "$f" --out_dir "$o" --dcdi_repo "$EXT/DCDI" \
                --reg_coeff 0.5 --float64 --threads 4 --time_budget 0 $flow > "$o/run.log" 2>&1 ;;
        gies)  # the cluster used R pcalg; without R (setup_envs.sh cama_r), the Python port (gies 0.0.3)
            if [ -x "$RSCRIPT" ]; then
                "$PY_BASELINES" -u "$BL/gies/run_gies.py" --graph_file "$f" --out_dir "$o" --rscript "$RSCRIPT" > "$o/run.log" 2>&1
            else
                echo "  [gies] no Rscript at $RSCRIPT: using the Python port, not the cluster's pcalg"
                "$PY_BASELINES" -u "$BL/gies/run_gies.py" --graph_file "$f" --out_dir "$o" --backend python > "$o/run.log" 2>&1
            fi ;;
        igsp_gaussian)
            "$PY_BASELINES" -u "$BL/igsp/run_igsp.py" --graph_file "$f" --out_dir "$o" --ci_test gaussian > "$o/run.log" 2>&1 ;;
        igsp_rcit)
            "$PY_BASELINES" -u "$BL/igsp/run_igsp.py" --graph_file "$f" --out_dir "$o" --ci_test rcit > "$o/run.log" 2>&1 ;;
        *) echo "unknown method $m (enco pacer pacer_analytic dcdi gies igsp_gaussian igsp_rcit)" > "$o/run.log"; return 1 ;;
    esac
}

# shellcheck disable=SC2086
run_all baselines $METHODS
