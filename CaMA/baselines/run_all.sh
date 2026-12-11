#!/bin/bash
# Run one baseline over the CLEAR synthetic sweep: every (node size, dataset, DAG) of one or more graph settings and
# intervention types, in ONE job queue (smallest node size first across all of them), the same DAGs and rows as our
# runs (see ../synthetic/run_scripts/run_common.sh), under one time budget. Then summarize.py tabulates every method
# against CLEAR on the same DAGs.
#
# Usage:   GRAPHS="<graph> ..." [INTERVS="shifted knockout"] ./run_all.sh <method>      (GRAPH= / INTERV= also work)
#   GRAPHS   e1_erdos e2_erdos e4_erdos e1_sf e2_sf   (folders under $DATA_BASE; a missing one is skipped)
#   INTERVS  shifted (default: dag_<k>_shifted.npz, N(2,1) targets) and/or knockout (dag_<k>_knockout.npz, N(0,1)
#            targets); both files of a DAG share the graph and the observational data
#   method   gies igsp igsp_gaussian dcdi enco pacer pacer_analytic
#
# Protocol (identical for every method; see README.md, "Evaluation protocol"):
#   data       common.load_input: seed 42, 5000 observational rows, 500 per regime, every node intervened
#   settings   the authors' defaults, except where noted in each run_<method>.py and below; nothing is tuned against
#              the true graph
#   budget     JOB_TIMEOUT seconds per run (default 6 h). A run that exceeds it is killed and recorded as a timeout
#              (status.json); then, across the whole queue (every graph and intervention type of this call):
#                SIZE_CUTOFF=larger (default)    every LARGER node size is cancelled; the other DAGs of the same size
#                                                still run, each with its own budget
#                SIZE_CUTOFF=same_and_larger     every job of the SAME node size or larger is cancelled, including
#                                                same-size jobs already running (killed)
#              Cancelled jobs are recorded too (status.json), so "does not scale" is a reported outcome, not a missing
#              cell. FAILED runs are recorded the same way.
#
# Per-method settings (as synthetic/run_scripts/baselines/run_baselines.sh for the four methods it ran):
#   enco    hidden 64, lambda_sparse 0.004 at 10 nodes / 0.01 otherwise (matched to ours), flow head on nn_nn;
#           >= 100 nodes: --use_theta_only_stage (ENCO's large-graph recipe)
#   pacer   hdim 64, per-edge lambda 0.004 / 0.01 (x N(N-1)/2), 5k / 10k / 20k / 40k steps at 10 / 50 / 100 / 500
#   pacer_analytic  run_pacer.py --fit_analytic: PACER's analytic estimator (linear-Gaussian mechanisms, no MC
#           sampling), the same per-size lambda and steps as pacer (no hidden layers); env pacer. Do not share GPUs
#           with a running pacer / pacer_analytic: JAX preallocates ~75% of the GPU's memory
#   dcdi    DCDI-G, DCDI-DSF on nn_nn, reg_coeff 0.5, float64 (float32 diverged to NaN at 50 nodes), DCDI_THREADS
#           CPU threads per run; DCDI_TIME_BUDGET seconds of training (default 0 = none): a run still training then
#           is stopped and DCDI's own final thresholding applied (dcdi/dcdi_launcher.py), so it yields a graph
#           flagged time_limited instead of nothing. JOB_TIMEOUT stays the hard backstop.
#   igsp    alpha = alpha_inv = 1e-3; Gaussian tests on linear data, RCIT on anm / nn_nn
#   igsp_gaussian  igsp with Gaussian (partial-correlation) tests on EVERY dataset (the common IGSP baseline setup;
#           scales to 500 nodes, misspecified on anm / nn_nn); own folder <OUT_BASE>/igsp_gaussian
#   gies    pcalg BIC score
#
# Inputs:  $DATA_BASE/<graph>/data_p<N>_..._<dataset>/dag_<k>_<interv>.npz: every such file of the folder, used once
#          dag_<k>/provenance.json lists it (the DAG is fully generated; otherwise [NOT READY], picked up by a rerun),
#          as ../synthetic/run_scripts/run_common.sh
# Outputs: $OUT_BASE/<method>/<graph>/<interv>/<data_name>/dag_<k>/  (one folder per method next to CLEAR's
#          $OUT_BASE/CaMA/<graph>/<interv>/, same layout below it; common.py format; metrics_log.json = done;
#          status.json = failed / timeout / cancelled). Finished runs are skipped: safe to relaunch.
#
# Environment (python interpreters are taken from conda envs, no activation needed):
#   GPU_LIST="0 1 2 3"  one worker per entry (CPU methods: entries only set the parallelism, e.g. "0 0 0 0")
#   NODE_SIZES="10 50 100 500"  DATASETS="linear_var_gaussian anm_var_gaussian nn_nn"
#   DATA_BASE / OUT_BASE  default: /data/linjeffe/CaMA/{synthetic,experiments/synthetic} where that data exists (uhler8),
#              /home/linjeffe/projects/CaMA/{data/synthetic,experiments/synthetic} on uhler10-12 (no /data), and
#              CaMA/synthetic/{data,experiments} in this repository anywhere else
#   EXTERNAL_ROOT  CONDA_BASE=$(conda info --base)
#   ENV_<METHOD>  conda env per method (defaults: causal_baselines for gies igsp dcdi, grn_transform for enco, pacer
#                 for pacer; where those do not exist, the envs setup_envs.sh makes: cama_baselines, cama, cama_pacer)
#                 R_ENV=r_baselines, else cama_r (Rscript for gies)
#   Needs Linux (flock). The 10-node example run (../synthetic/example_run/run_baselines.sh) runs the same commands anywhere.
#   JOB_TIMEOUT=21600   SIZE_CUTOFF=larger|same_and_larger   DCDI_TIME_BUDGET=0
#   DCDI_THREADS=4   EXTRA_ARGS=""   FORCE=1   DRY_RUN=1
#   PARTIAL_INTERV_FRAC=1  fraction of nodes whose interventional data is kept (as run_common.sh). < 1 -> results under
#              <method>/<graph>/<interv>_int<pct>/, and every DAG uses EXACTLY the targets CLEAR's run of that DAG kept:
#              its $CLEAR_BASE/<graph>/<interv>_int<pct>/graph_learning/<data_name>/dag_<k>/usable_interv_vars.json
#              (common.py --usable_vars_json). A DAG without that file is skipped ([NO CLEAR TARGETS]).
#   CLEAR_BASE=$OUT_BASE/CaMA
set -eu

USAGE="Usage: GRAPHS=\"<e1_erdos|e2_erdos|e4_erdos|e1_sf|e2_sf> ...\" [INTERVS=\"shifted knockout\"] $0 {gies|igsp|igsp_gaussian|dcdi|enco|pacer|pacer_analytic}"
METHOD="${1:-}"
case "$METHOD" in gies|igsp|igsp_gaussian|dcdi|enco|pacer|pacer_analytic) ;; *) echo "$USAGE" >&2; exit 1 ;; esac
SCRIPT_METHOD="$METHOD"; [ "$METHOD" = pacer_analytic ] && SCRIPT_METHOD=pacer   # pacer/run_pacer.py --fit_analytic
[ "$METHOD" = igsp_gaussian ] && SCRIPT_METHOD=igsp                              # igsp/run_igsp.py --ci_test gaussian
read -r -a GRAPHS_ARR <<< "${GRAPHS:-${GRAPH:-}}"
[ "${#GRAPHS_ARR[@]}" -gt 0 ] || { echo "$USAGE" >&2; exit 1; }
for g in "${GRAPHS_ARR[@]}"; do
    case "$g" in e1_erdos|e2_erdos|e4_erdos|e1_sf|e2_sf) ;; *) echo "unknown graph '$g'" >&2; exit 1 ;; esac
done
read -r -a INTERVS_ARR <<< "${INTERVS:-${INTERV:-shifted}}"
for iv in "${INTERVS_ARR[@]}"; do
    case "$iv" in shifted|knockout) ;; *) echo "INTERV(S) must be shifted and/or knockout, got '$iv'" >&2; exit 1 ;; esac
done
SIZE_CUTOFF="${SIZE_CUTOFF:-larger}"
case "$SIZE_CUTOFF" in larger|same_and_larger) ;; *) echo "SIZE_CUTOFF must be larger or same_and_larger" >&2; exit 1 ;; esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# uhler8 keeps the data and results on /data; uhler10-12 keep them in the home folder (they must not use /data)
if [ -d /data/linjeffe/CaMA/synthetic ]; then DEF_DATA=/data/linjeffe/CaMA/synthetic; DEF_OUT=/data/linjeffe/CaMA/experiments/synthetic
elif [ -d /home/linjeffe/projects/CaMA ]; then DEF_DATA=/home/linjeffe/projects/CaMA/data/synthetic; DEF_OUT=/home/linjeffe/projects/CaMA/experiments/synthetic
else DEF_DATA="$(cd "$HERE/../synthetic" && pwd)/data"; DEF_OUT="$(cd "$HERE/../synthetic" && pwd)/experiments"; fi
DATA_BASE="${DATA_BASE:-$DEF_DATA}"
OUT_BASE="${OUT_BASE:-$DEF_OUT}"
EXTERNAL_ROOT="${EXTERNAL_ROOT:-$HERE/external}"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
JOB_TIMEOUT="${JOB_TIMEOUT:-21600}"
DCDI_TIME_BUDGET="${DCDI_TIME_BUDGET:-0}"; DCDI_THREADS="${DCDI_THREADS:-4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"; FORCE="${FORCE:-0}"; DRY_RUN="${DRY_RUN:-0}"
CLEAR_BASE="${CLEAR_BASE:-$OUT_BASE/CaMA}"
PARTIAL_INTERV_FRAC="${PARTIAL_INTERV_FRAC:-1}"
PARTIAL_TAG="$(python3 -c "import sys; f=float(sys.argv[1]); assert 0 <= f <= 1; print('' if f == 1 else f'_int{round(f*100):d}')" "$PARTIAL_INTERV_FRAC")" \
    || { echo "PARTIAL_INTERV_FRAC must be in [0, 1], got '$PARTIAL_INTERV_FRAC'" >&2; exit 1; }
read -r -a GPUS <<< "${GPU_LIST:-0 1 2 3}"
read -r -a NODE_SIZES_ARR <<< "${NODE_SIZES:-10 50 100 500}"
read -r -a DATASETS_ARR <<< "${DATASETS:-linear_var_gaussian anm_var_gaussian nn_nn}"
[ -z "${DAG_COUNTS:-}" ] || echo "[NOTE] DAG_COUNTS is no longer used: every generated dag_<k>_<interv>.npz is run" >&2

# conda env per method: the cluster's env if it exists, else the one setup_envs.sh creates
first_env() { local e; for e in "$@"; do [ -x "$CONDA_BASE/envs/$e/bin/python" ] || [ -x "$CONDA_BASE/envs/$e/bin/Rscript" ] && { echo "$e"; return; }; done; echo "$1"; }
case "$METHOD" in
    enco) default_env=$(first_env grn_transform cama) ;; pacer|pacer_analytic) default_env=$(first_env pacer cama_pacer) ;;
    *) default_env=$(first_env causal_baselines cama_baselines) ;;
esac
env_var="ENV_$(echo "$METHOD" | tr '[:lower:]' '[:upper:]')"
PY="$CONDA_BASE/envs/${!env_var:-$default_env}/bin/python"
RSCRIPT="$CONDA_BASE/envs/${R_ENV:-$(first_env r_baselines cama_r)}/bin/Rscript"
[ -x "$PY" ] || { echo "no python at $PY (set $env_var or CONDA_BASE)" >&2; exit 1; }
case "$METHOD" in gies) [ -x "$RSCRIPT" ] || { echo "no Rscript at $RSCRIPT (set R_ENV)" >&2; exit 1; } ;; esac

nodes_of() { echo "$1" | sed -E 's/^data_p([0-9]+)_.*/\1/'; }
suffix_of() { echo "$1" | sed -E 's/^data_p[0-9]+_e[0-9.]+_n[0-9]+_//'; }
lam_for() { [ "$1" = 10 ] && echo 0.004 || echo 0.01; }

build_cmd() {  # <data_name> <dag_file> <out_dir> [<usable_vars_json>]; sets CMD
    local name="$1" f="$2" out="$3" uj="${4:-}" n s
    n="$(nodes_of "$name")"; s="$(suffix_of "$name")"
    CMD=("$PY" -u "$HERE/$SCRIPT_METHOD/run_$SCRIPT_METHOD.py" --graph_file "$f" --out_dir "$out")
    [ -n "$uj" ] && CMD+=(--usable_vars_json "$uj" --partial_interv_frac "$PARTIAL_INTERV_FRAC")
    case "$METHOD" in
        gies) CMD+=(--rscript "$RSCRIPT") ;;
        igsp) [ "$s" = linear_var_gaussian ] && CMD+=(--ci_test gaussian) || CMD+=(--ci_test rcit) ;;
        igsp_gaussian) CMD+=(--ci_test gaussian) ;;
        dcdi) CMD+=(--dcdi_repo "$EXTERNAL_ROOT/DCDI" --reg_coeff 0.5 --float64 --threads "$DCDI_THREADS"
                    --time_budget "$DCDI_TIME_BUDGET")
              [ "$s" = nn_nn ] && CMD+=(--use_flow_model) ;;
        enco) CMD+=(--enco_repo "$EXTERNAL_ROOT/ENCO" --hidden_size 64 --lambda_sparse "$(lam_for "$n")")
              [ "$s" = nn_nn ] && CMD+=(--use_flow_model)
              case "$n" in
                  100) CMD+=(--use_theta_only_stage --max_graph_stacking 10 --model_iters 2000) ;;
                  500) CMD+=(--use_theta_only_stage --max_graph_stacking 1 --model_iters 4000 --theta_only_iters 2000
                             --batch_size 64 --GF_num_batches 2) ;;
              esac ;;
        pacer|pacer_analytic) local steps
               case "$n" in 10) steps=5000 ;; 50) steps=10000 ;; 100) steps=20000 ;; *) steps=40000 ;; esac
               CMD+=(--pacer_repo "$EXTERNAL_ROOT/PACER" --n_steps "$steps"
                     --lambd "$(python3 -c "print(f'{$(lam_for "$n") * $n * ($n - 1) / 2:g}')")")
               if [ "$METHOD" = pacer_analytic ]; then CMD+=(--fit_analytic); else CMD+=(--hdim 64); fi ;;
    esac
    # shellcheck disable=SC2206
    [ -n "$EXTRA_ARGS" ] && CMD+=($EXTRA_ARGS)
    return 0
}

write_status() {  # <out_dir> <status> <seconds> <note>
    printf '{"status": "%s", "seconds": %s, "timeout": %s, "note": "%s", "host": "%s"}\n' \
        "$2" "$3" "$JOB_TIMEOUT" "$4" "$(hostname -s)" > "$1/status.json"
}

JOBS=(); n_done=0; n_wait=0; n_notgt=0
for g in "${GRAPHS_ARR[@]}"; do
    [ -d "$DATA_BASE/$g" ] || echo "[NO DATA] $g: $DATA_BASE/$g not found, skipped"
done
for n in "${NODE_SIZES_ARR[@]}"; do
  for iv in "${INTERVS_ARR[@]}"; do
    for g in "${GRAPHS_ARR[@]}"; do
      DATA_ROOT="$DATA_BASE/$g"; [ -d "$DATA_ROOT" ] || continue
      for ds in "${DATASETS_ARR[@]}"; do
        # dataset folder data_p<N>_..._<dataset> (the middle part depends on the graph type), exactly one
        found=(); while IFS= read -r x; do found+=("$x"); done < <(cd "$DATA_ROOT" && ls -d data_p${n}_*_${ds} 2>/dev/null || true)
        if [ "${#found[@]}" -eq 0 ]; then echo "[NO DATA] $g p$n $ds: no data_p${n}_*_${ds} in $DATA_ROOT"; continue; fi
        if [ "${#found[@]}" -gt 1 ]; then echo "$g p$n $ds: ${#found[@]} data folders match in $DATA_ROOT: ${found[*]}" >&2; exit 1; fi
        name="${found[0]}"
        dag_files=(); while IFS= read -r x; do dag_files+=("$x"); done < <(ls "$DATA_ROOT/$name"/dag_*_"$iv".npz 2>/dev/null \
            | grep -E "/dag_[0-9]+_${iv}\.npz\$" | sort -V || true)
        if [ "${#dag_files[@]}" -eq 0 ]; then echo "[NO DATA] $g $name: no dag_*_${iv}.npz"; continue; fi
        for f in "${dag_files[@]}"; do
            dag="$(basename "$f" "_${iv}.npz")"   # dag_<k>
            if ! grep -q "\"$(basename "$f")\"" "$DATA_ROOT/$name/$dag/provenance.json" 2>/dev/null; then
                echo "[NOT READY] $g $name/$dag: still being generated"; n_wait=$((n_wait + 1)); continue
            fi
            ivdir="$iv$PARTIAL_TAG"; uj=""
            if [ -n "$PARTIAL_TAG" ]; then
                uj="$CLEAR_BASE/$g/$ivdir/graph_learning/$name/$dag/usable_interv_vars.json"
                if [ ! -f "$uj" ]; then echo "[NO CLEAR TARGETS] $g $ivdir $name/$dag: no $uj"; n_notgt=$((n_notgt + 1)); continue; fi
            fi
            out="$OUT_BASE/$METHOD/$g/$ivdir/$name/$dag"
            if [ "$FORCE" != 1 ] && [ -f "$out/metrics_log.json" ]; then n_done=$((n_done + 1)); continue; fi
            JOBS+=("$n|$g/$ivdir/$name|$f|$out|$uj")
        done
      done
    done
  done
done
# smallest sizes first (across every graph and intervention type): the timeout cutoff then cancels only from the
# first size that cannot finish
IFS=$'\n' JOBS=($(printf '%s\n' "${JOBS[@]+"${JOBS[@]}"}" | sort -t'|' -k1,1n -s)); unset IFS
echo "$METHOD on ${GRAPHS_ARR[*]} (${INTERVS_ARR[*]}$( [ -n "$PARTIAL_TAG" ] && echo ", partial_interv_frac=$PARTIAL_INTERV_FRAC -> *$PARTIAL_TAG, targets from $CLEAR_BASE, $n_notgt without CLEAR targets")): ${#JOBS[@]} job(s), $n_done done, $n_wait not generated yet; python $PY; slots ${GPUS[*]}; timeout ${JOB_TIMEOUT}s, cutoff $SIZE_CUTOFF"
echo "  data $DATA_BASE/<graph>/*/dag_<k>_<interv>.npz   out $OUT_BASE/$METHOD/<graph>/<interv>$PARTIAL_TAG"
[ "${#JOBS[@]}" -eq 0 ] && exit 0
if [ "$DRY_RUN" = 1 ]; then
    echo "[DRY RUN] jobs per node size:"; printf '%s\n' "${JOBS[@]}" | cut -d'|' -f1 | uniq -c | sed 's/^/   /'
    IFS='|' read -r n label f out uj <<< "${JOBS[0]}"; build_cmd "$(basename "$label")" "$f" "$out" "$uj"
    echo "[DRY RUN] first job: ${CMD[*]}"; exit 0
fi

QDIR="$OUT_BASE/.baseline_queues"; mkdir -p "$QDIR"
Q="$QDIR/$METHOD.$(hostname -s).$$"; printf '%s\n' "${JOBS[@]}" > "$Q"; echo 0 > "$Q.idx"; echo 999999 > "$Q.cutoff"
pop_job() { ( flock -x 200; i=$(cat "$Q.idx"); if [ "$i" -lt "$(wc -l < "$Q")" ]; then sed -n "$((i + 1))p" "$Q"
              echo $((i + 1)) > "$Q.idx"; fi ) 200>"$Q.lock"; }
cutoff() { cat "$Q.cutoff"; }
set_cutoff() { ( flock -x 200; [ "$1" -lt "$(cat "$Q.cutoff")" ] && echo "$1" > "$Q.cutoff" ) 200>"$Q.lock"; }
over_cutoff() {  # <nodes>: is this size cancelled by a timeout?
    if [ "$SIZE_CUTOFF" = same_and_larger ]; then [ "$1" -ge "$(cutoff)" ]; else [ "$1" -gt "$(cutoff)" ]; fi
}

worker() {
    local gpu="$1" job n label name f out uj pg start rc
    while job="$(pop_job)"; [ -n "$job" ]; do
        IFS='|' read -r n label f out uj <<< "$job"; name="$(basename "$label")"; mkdir -p "$out"; rm -f "$out/status.json"
        if over_cutoff "$n"; then
            write_status "$out" cancelled 0 "not started: a p$(cutoff) run of $METHOD timed out (SIZE_CUTOFF=$SIZE_CUTOFF)"
            echo "[slot $gpu] --- $label/$(basename "$out") cancelled (p$(cutoff) timed out)"; continue
        fi
        build_cmd "$name" "$f" "$out" "$uj"
        echo "[slot $gpu] $(date +%T) === $METHOD $label/$(basename "$out")"
        CUDA_VISIBLE_DEVICES="$gpu" WANDB_MODE=disabled setsid "${CMD[@]}" > "$out/run.log" 2>&1 &
        pg=$!; start=$(date +%s); rc=
        while kill -0 "$pg" 2> /dev/null; do
            if [ $(( $(date +%s) - start )) -ge "$JOB_TIMEOUT" ]; then rc=timeout; set_cutoff "$n"
            elif over_cutoff "$n"; then rc=cancelled; fi
            if [ -n "$rc" ]; then kill -TERM -- "-$pg" 2> /dev/null; sleep 10; kill -KILL -- "-$pg" 2> /dev/null; break; fi
            sleep 15
        done
        if [ -z "$rc" ]; then wait "$pg" && rc=0 || rc=failed; else wait "$pg" 2> /dev/null || true; fi
        local secs=$(( $(date +%s) - start ))
        case "$rc" in
            0) if [ -f "$out/metrics_log.json" ]; then echo "[slot $gpu] $(date +%T) done $label/$(basename "$out") (${secs}s)"
               else write_status "$out" failed "$secs" "exit 0 but no metrics_log.json"
                    echo "[slot $gpu] !!! $label/$(basename "$out"): no metrics"; fi ;;
            failed)    write_status "$out" failed "$secs" "non-zero exit, see run.log"
                       echo "[slot $gpu] !!! $label/$(basename "$out") FAILED (see $out/run.log)" ;;
            timeout)   write_status "$out" timeout "$secs" "killed after JOB_TIMEOUT; SIZE_CUTOFF=$SIZE_CUTOFF from p$n"
                       echo "[slot $gpu] !!! $label/$(basename "$out") TIMED OUT at ${secs}s: cancelling p$n $([ "$SIZE_CUTOFF" = same_and_larger ] && echo "and larger" || echo "larger sizes (p$n+1 up)")" ;;
            cancelled) write_status "$out" cancelled "$secs" "killed: a p$(cutoff) run of $METHOD timed out (SIZE_CUTOFF=$SIZE_CUTOFF)"
                       echo "[slot $gpu] --- $label/$(basename "$out") killed (p$(cutoff) timed out)" ;;
        esac
    done
}
pids=(); for g in "${GPUS[@]}"; do worker "$g" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || true; done
c="$(cutoff)"; rm -f "$Q" "$Q.idx" "$Q.lock" "$Q.cutoff"
[ "$c" -lt 999999 ] && echo "!!! $METHOD: a p$c run timed out; SIZE_CUTOFF=$SIZE_CUTOFF cancelled the rest from p$c"
echo "Done: $METHOD on ${GRAPHS_ARR[*]} (${INTERVS_ARR[*]})   (python $HERE/summarize.py --interv <interv> to tabulate)"
