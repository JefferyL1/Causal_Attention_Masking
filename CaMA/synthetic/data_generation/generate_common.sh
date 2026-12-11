#!/bin/bash
# Shared body of the CLEAR synthetic data sweep. Do not run directly: run one of the wrappers, which set GRAPHS and
# then source this file:
#   generate_all.sh        every graph setting below, both intervention types, in ONE shared job pool (use this on uhler8)
#   generate_e1_erdos.sh   Erdos-Renyi,     expected degree 1 (~1 parent per node)
#   generate_e2_erdos.sh   Erdos-Renyi,     expected degree 2
#   generate_e4_erdos.sh   Erdos-Renyi,     expected degree 4
#   generate_e1_sf.sh      Barabasi-Albert, 1 parent per new node (scale-free tree; preferential-attachment power 1)
#   generate_e2_sf.sh      Barabasi-Albert, 2 parents per new node (scale-free; preferential-attachment power 1)
#
# Data (DCDI framework, generator in the data_generation branch):
#   nodes 10 / 50 / 100 / 500 with 10 / 5 / 5 / 5 DAGs
#   datasets linear_var_gaussian  linear mechanism, weights ~ U(0.25, 1) with random signs, Gaussian noise rescaled
#                                 by a per-node random scale (variable_gaussian)
#            anm_var_gaussian     additive noise model: random function drawn from a GP with RBF kernel (length scale
#                                 1) over the parents, fit with a GP regressor; variable_gaussian noise
#            nn_nn                NN mechanism (weights ~ N(0, 1)) fed with NN noise (noise net weights ~ N(0, 0.5^2),
#                                 output standardized to mean 0 / variance 1, then rescaled by a per-node random scale)
#   root causes ~ Uniform(-1, 1), noise coefficient 0.4, nb_points = 1000 x nodes
#   interventions: perfect (structural), one target per regime, every node intervened once (--cover), the target's
#            value drawn from
#              shifted    N(2, 1)  (generate_data.py --struct-interv-distr shifted_normal = NormalCause(2))
#              knockout  N(0, 1)  (generate_data.py --struct-interv-distr normal        = NormalCause())
#   --standardize: every variable z-scored with the mean / std of that DAG's observational data, applied identically
#            to the observational and interventional data (avoids varsortability; statistics in
#            dag_<k>/standardization.npz). Then --save, and turn_into_enco_data.py -> dag_<k>_shifted.npz / dag_<k>_knockout.npz.
#   Shifted and knockout share everything except the intervention: one generate_data.py run per DAG draws the
#   graph, the mechanisms (incl. each node's noise scale) and the observational data once, then samples the
#   interventional data twice, with N(2, 1) and with N(0, 1) targets (--extra-struct-interv-distr normal). Both use
#   the same standardization (the observational statistics). The interventional samples are independent draws.
#
# Output: one folder per graph and dataset, holding both interventions:
#           $OUT_ROOT/<graph tag>/data_p<N>_e<E>_n<1000N>_<dataset>/
#             dag_<k>_shifted.npz       shifted  N(2, 1)
#             dag_<k>_knockout.npz      knockout N(0, 1)   (same adj_matrix, data_obs and standardization as the
#                                                           shifted npz; only data_int differs)
#             dag_<k>/                  DAG.npy (graph), generator.pkl (mechanisms, incl. noise scales),
#                                       standardization.npz, intervention[_normal].csv, regime[_normal].csv,
#                                       args.json, provenance.json (exact command, seeds, code commit, library
#                                       versions, thread settings, sha256 of every file)
#         logs in $OUT_ROOT/<graph tag>/logs/.
#   Size: the npz data is stored as float32 (the model casts to float32 on load), and the raw float64 arrays
#   (data.npy, data_interv*.npy) are deleted after conversion: about 300 GB for the full sweep instead of ~1.1 TB.
#   Both are recoverable exactly: python <CODE_DIR>/regenerate_dag.py <folder>/dag_<k> [--restore] reruns the
#   recorded command and checks every file against its recorded sha256. New data from the same graph and
#   mechanisms: generate_data.py --load-from <folder> (reuses dag_<k>/generator.pkl).
#   KEEP_RAW=1 keeps the raw arrays; FLOAT32=0 stores the npz as float64.
#         E is generate_data.py's own folder naming, nodes x expected degree: for degree 1 the flag is not passed, so
#         E = N exactly as in the earlier runs (e.g. data_p50_e50_n50000_nn_nn); for other degrees argparse makes it a
#         float (e.g. data_p50_e200.0_n50000_nn_nn). For Barabasi-Albert E is nominal: the true edge count is
#         m*N - m(m+1)/2.
#
# Parallelism: below BIG_NODES, one job = one (graph, nodes, dataset) generate_data.py run over all its DAGs; at
#   BIG_NODES and above, one job per DAG (--dag-start k --dag-end k; the output is identical, since DAG k is seeded
#   from (seed, k) alone), so the slow 500-node DAGs run side by side instead of one after another. All jobs go into
#   one pool of MAX_JOBS slots: big jobs first, slowest mechanism first (anm, nn, linear); at most MAX_BIG_JOBS big
#   jobs at once (each holds ~10-15 GB at 500 nodes: 500 x 500k observational + 2 x 500k interventional float64,
#   plus the GP/NN mechanisms). Each job's BLAS threads = max(1, CPUs / MAX_JOBS) unless THREADS_PER_JOB is set.
#
# Environment overrides:
#   GRAPHS="e1_erdos ..." (set by the wrapper)   INTERVS="shifted knockout" (or "shifted": no knockout)
#   NODE_SIZES="10 50 100 500"  DAG_COUNTS="10 5 5 5"  DATASETS="linear_var_gaussian anm_var_gaussian nn_nn"
#   OUT_ROOT=...   CODE_DIR=...   CONDA_ENV=dcdi ("" = use the current python3)
#   MAX_JOBS=<#CPUs>   MAX_BIG_JOBS=24   BIG_NODES=500 (node sizes >= this count as big)   THREADS_PER_JOB=<auto>
#   DRY_RUN=1 (print the job list and exit)   SEED=0 (base seed; each job gets its own seed derived from it)
#   KEEP_RAW=0 (1 = keep data.npy / data_interv*.npy)   FLOAT32=1 (0 = store the npz as float64)
# Finished DAGs are skipped by generate_data.py (args.json match + all files present), so the script can be relaunched
# (runs made with other arguments, e.g. without the knockout or the seed, are regenerated).

set -u

: "${GRAPHS:?set by the wrapper}"
read -r -a GRAPHS_ARR <<< "$GRAPHS"
read -r -a INTERVS_ARR <<< "${INTERVS:-shifted knockout}"

GEN_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Default data folder: the cluster data folders if they exist (uhler8: /data; uhler10-12: home), otherwise
# CaMA/synthetic/data in this repository -- the same defaults run_scripts/run_common.sh reads from.
if [ -d /data/linjeffe/CaMA ]; then DEF_OUT=/data/linjeffe/CaMA/synthetic
elif [ -d /home/linjeffe/projects/CaMA ]; then DEF_OUT=/home/linjeffe/projects/CaMA/data/synthetic
else DEF_OUT="$(cd "$GEN_HERE/.." && pwd)/data"; fi
OUT_ROOT="${OUT_ROOT:-$DEF_OUT}"
CODE_DIR="${CODE_DIR:-$GEN_HERE/code}"   # the generator copied into this repo (data_generation/code)
CONDA_ENV="${CONDA_ENV-dcdi}"            # activated if it exists; otherwise the current python3 is used
NCPU="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"
MAX_JOBS="${MAX_JOBS:-$NCPU}"
MAX_BIG_JOBS="${MAX_BIG_JOBS:-24}"
BIG_NODES="${BIG_NODES:-500}"
THREADS_PER_JOB="${THREADS_PER_JOB:-$(( NCPU / MAX_JOBS > 0 ? NCPU / MAX_JOBS : 1 ))}"
DRY_RUN="${DRY_RUN:-0}"
SEED="${SEED:-0}"
KEEP_RAW="${KEEP_RAW:-0}"
FLOAT32="${FLOAT32:-1}"
read -r -a NODE_SIZES_ARR <<< "${NODE_SIZES:-10 50 100 500}"
read -r -a DAG_COUNTS_ARR <<< "${DAG_COUNTS:-10 5 5 5}"
read -r -a DATASETS_ARR <<< "${DATASETS:-linear_var_gaussian anm_var_gaussian nn_nn}"

GEN="$CODE_DIR/generate_data.py"
TURN_INTO_ENCO="$CODE_DIR/../turn_into_enco_data.py"

if [ "${#NODE_SIZES_ARR[@]}" -ne "${#DAG_COUNTS_ARR[@]}" ]; then
    echo "NODE_SIZES and DAG_COUNTS must have the same length" >&2; exit 1
fi

# graph tag -> "degree dag_type ba_power"
graph_spec() {
    case "$1" in
        e1_erdos) echo "1 erdos 1.0" ;;
        e2_erdos) echo "2 erdos 1.0" ;;
        e4_erdos) echo "4 erdos 1.0" ;;
        e1_sf)    echo "1 barabasi 1.0" ;;
        e2_sf)    echo "2 barabasi 1.0" ;;
        *) echo "unknown graph $1 (e1_erdos, e2_erdos, e4_erdos, e1_sf, e2_sf)" >&2; return 1 ;;
    esac
}
# intervention type -> generate_data.py --struct-interv-distr
interv_distr() {
    case "$1" in
        shifted)   echo "shifted_normal" ;;
        knockout|knockdown) echo "normal" ;;
        *) echo "unknown intervention type $1 (shifted, knockout)" >&2; return 1 ;;
    esac
}
# dataset name -> "mechanism noise"
combo_for() {
    case "$1" in
        linear_var_gaussian) echo "linear variable_gaussian" ;;
        anm_var_gaussian)    echo "anm variable_gaussian" ;;
        nn_nn)               echo "nn nn" ;;
        *) echo "unknown dataset $1 (linear_var_gaussian, anm_var_gaussian, nn_nn)" >&2; return 1 ;;
    esac
}
for g in "${GRAPHS_ARR[@]}"; do graph_spec "$g" > /dev/null || exit 1; done
for iv in "${INTERVS_ARR[@]}"; do interv_distr "$iv" > /dev/null || exit 1; done
# shifted is the primary intervention (dag_<k>/data_interv.npy); knockout is optional and reuses its DAGs
case " ${INTERVS_ARR[*]} " in *" shifted "*) ;; *) echo "INTERVS must include shifted (knockout reuses its DAGs)" >&2; exit 1 ;; esac
WITH_KD=0; case " ${INTERVS_ARR[*]} " in *" knockout "*|*" knockdown "*) WITH_KD=1 ;; esac
for ds in "${DATASETS_ARR[@]}"; do combo_for "$ds" > /dev/null || exit 1; done

# --- Job list: largest node size first (the long jobs start early), slowest mechanism first, then graph ---
#     big sizes: one job per DAG ("... k"); smaller sizes: one job for all DAGs ("... 0")
SLOW_FIRST=()
for ds in anm_var_gaussian nn_nn linear_var_gaussian; do
    case " ${DATASETS_ARR[*]} " in *" $ds "*) SLOW_FIRST+=("$ds") ;; esac
done
JOBS=()   # "graph nodes dags dataset dag(0 = all)"
for idx in $(for i in "${!NODE_SIZES_ARR[@]}"; do echo "${NODE_SIZES_ARR[$i]} $i"; done | sort -k1,1nr | awk '{print $2}'); do
    nodes="${NODE_SIZES_ARR[$idx]}"; dags="${DAG_COUNTS_ARR[$idx]}"
    for ds in "${SLOW_FIRST[@]}"; do
        for g in "${GRAPHS_ARR[@]}"; do
            if [ "$nodes" -ge "$BIG_NODES" ]; then
                for k in $(seq 1 "$dags"); do JOBS+=("$g $nodes $dags $ds $k"); done
            else
                JOBS+=("$g $nodes $dags $ds 0")
            fi
        done
    done
done
dag_label() { if [ "$1" = "0" ]; then echo "$2 DAGs"; else echo "DAG $1/$2"; fi; }

echo "Graphs: ${GRAPHS_ARR[*]} | interventions: ${INTERVS_ARR[*]} | ${#JOBS[@]} jobs"
echo "Pool: MAX_JOBS=$MAX_JOBS (of $NCPU CPUs), MAX_BIG_JOBS=$MAX_BIG_JOBS (nodes >= $BIG_NODES), $THREADS_PER_JOB BLAS thread(s)/job"
echo "Output: $OUT_ROOT/<graph>/<dataset folder>/dag_<k>_shifted.npz + dag_<k>_knockout.npz   Generator: $CODE_DIR"
if [ "$DRY_RUN" = "1" ]; then
    for j in "${JOBS[@]}"; do
        read -r g nodes dags ds dk <<< "$j"
        echo "  $g/p${nodes}_${ds}  ($(dag_label "$dk" "$dags"), graph=$(graph_spec "$g"), interventions=${INTERVS_ARR[*]})"
    done
    exit 0
fi

if [ -n "$CONDA_ENV" ] && [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    set +u
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV" 2>/dev/null || echo "conda env '$CONDA_ENV' not found; using $(command -v python3)" >&2
    set -u
fi

# --- Preflight: the generator must support every option this sweep relies on ---
[ -f "$GEN" ] && [ -f "$TURN_INTO_ENCO" ] || { echo "generator not found under $CODE_DIR" >&2; exit 1; }
HELP="$(python3 "$GEN" --help 2>&1)" || { echo "$GEN --help failed:" >&2; echo "$HELP" >&2; exit 1; }
for opt in --standardize --dag-type --ba-power --nn-noise-weight-std --no-nn-noise-standardize --shared-noise --seed \
           --extra-struct-interv-distr --force; do
    if ! grep -q -- "$opt" <<< "$HELP"; then
        echo "$GEN has no $opt: this checkout of the data_generation branch is too old for this sweep." >&2
        echo "Update it (or point CODE_DIR at one that has the per-node noise scale, --seed, --standardize and --dag-type)." >&2
        exit 1
    fi
done
CONV_HELP="$(python3 "$TURN_INTO_ENCO" --help 2>&1)"
for opt in --float32 --prune-raw --name --dag; do
    grep -q -- "$opt" <<< "$CONV_HELP" || { echo "$TURN_INTO_ENCO has no $opt: update the data_generation checkout" >&2; exit 1; }
done
[ -f "$CODE_DIR/regenerate_dag.py" ] || { echo "$CODE_DIR/regenerate_dag.py missing: update the data_generation checkout" >&2; exit 1; }
CONV_FLAGS=(--name =shifted --name normal=knockout)   # dag_<k>_shifted.npz, dag_<k>_knockout.npz
[ "$FLOAT32" = "1" ] && CONV_FLAGS+=(--float32)
[ "$KEEP_RAW" = "1" ] || CONV_FLAGS+=(--prune-raw)
# the intervention targets must still be N(2, 1) (shifted_normal) and N(0, 1) (normal)
grep -A2 'target_distribution == "shifted_normal"' "$CODE_DIR/dag_generator.py" | grep -q 'target_distribution = NormalCause(2)$' \
    || { echo "dag_generator.py: 'shifted_normal' is no longer NormalCause(2); check the intervention target" >&2; exit 1; }
grep -A1 'target_distribution == "normal"' "$CODE_DIR/dag_generator.py" | grep -q 'target_distribution = NormalCause()$' \
    || { echo "dag_generator.py: 'normal' is no longer NormalCause(); check the knockout intervention target" >&2; exit 1; }
grep -q 'def __init__(self, mean=0, std=1' "$CODE_DIR/causal_mechanisms.py" \
    || { echo "causal_mechanisms.py: NormalCause defaults are no longer mean=0, std=1" >&2; exit 1; }

for g in "${GRAPHS_ARR[@]}"; do
    mkdir -p "$OUT_ROOT/$g/logs" || exit 1
done
df -h "$OUT_ROOT" | tail -1

graph_flags() {
    # degree 1 + erdos: pass neither flag, so folder names and args.json match the earlier runs exactly
    local degree="$1" dag_type="$2" ba_power="$3" f=()
    [ "$degree" != "1" ] && f+=(--expected-degree "$degree")
    if [ "$dag_type" != "erdos" ]; then f+=(--dag-type "$dag_type"); [ "$dag_type" = "barabasi" ] && f+=(--ba-power "$ba_power"); fi
    echo "${f[@]}"
}

run_one() {
    local g="$1" nodes="$2" dags="$3" ds="$4" dk="$5"   # dk: the one DAG this job generates, 0 = all of them
    local degree dag_type ba_power mechanism noise points tag out log folder k what
    local range_flags=() conv_dag=() ks
    read -r degree dag_type ba_power <<< "$(graph_spec "$g")"
    read -r mechanism noise <<< "$(combo_for "$ds")"
    points=$((nodes * 1000))
    tag="$g"
    out="$OUT_ROOT/$tag"
    log="$out/logs/p${nodes}_${ds}.log"; what="$tag p$nodes $ds"; ks="$(seq 1 "$dags")"
    if [ "$dk" != "0" ]; then
        log="$out/logs/p${nodes}_${ds}_dag${dk}.log"; what="$what dag_$dk"; ks="$dk"
        range_flags=(--dag-start "$dk" --dag-end "$dk"); conv_dag=(--dag "$dk")
    fi
    local nn_flags=()
    local kd_flags=()
    [ "$WITH_KD" = "1" ] && kd_flags=(--extra-struct-interv-distr "$(interv_distr knockout)")
    # one seed per (graph, nodes, dataset), derived from SEED; generate_data.py seeds DAG k from (seed, k)
    local job_seed
    job_seed="$(printf '%s' "$SEED:$g:$nodes:$ds" | cksum | cut -d' ' -f1)"
    [ "$noise" = "nn" ] && nn_flags=(--nn-noise-weight-std 0.5)   # = the defaults; explicit so args.json reads clearly
    cd "$out" || return 1
    export OMP_NUM_THREADS="$THREADS_PER_JOB" OPENBLAS_NUM_THREADS="$THREADS_PER_JOB" MKL_NUM_THREADS="$THREADS_PER_JOB"
    # graph_flags is intentionally unquoted (word-split into separate flags)
    # shellcheck disable=SC2046
    python3 "$GEN" \
        --mechanism "$mechanism" \
        --initial-cause uniform \
        --intervention-type structural \
        --struct-interv-distr "$(interv_distr shifted)" \
        ${kd_flags[@]+"${kd_flags[@]}"} \
        --noise "$noise" \
        ${nn_flags[@]+"${nn_flags[@]}"} \
        --nb-nodes "$nodes" \
        $(graph_flags "$degree" "$dag_type" "$ba_power") \
        --nb-dag "$dags" \
        ${range_flags[@]+"${range_flags[@]}"} \
        --nb-points "$points" \
        --intervention \
        --nb-interventions "$nodes" \
        --max-nb-target 1 \
        --cover \
        --standardize \
        --seed "$job_seed" \
        --suffix "$ds" \
        --save > "$log" 2>&1 || { echo "[FAIL] $what (generate_data.py), see $log"; return 1; }
    # the folder generate_data.py created (its e<...> part depends on how the degree was passed)
    folder="$(ls -d data_p${nodes}_e*_n${points}_${ds} 2>/dev/null | head -1)"
    [ -n "$folder" ] || { echo "[FAIL] $what: output folder not found, see $log"; return 1; }
    python3 "$TURN_INTO_ENCO" --input_dir "$folder" --output_dir "$folder" ${CONV_FLAGS[@]+"${CONV_FLAGS[@]}"} \
        ${conv_dag[@]+"${conv_dag[@]}"} >> "$log" 2>&1 \
        || { echo "[FAIL] $what (turn_into_enco_data.py), see $log"; return 1; }
    for k in $ks; do
        for f in "$folder/dag_${k}_shifted.npz" "$folder/dag_${k}/provenance.json" \
                 $( [ "$WITH_KD" = "1" ] && echo "$folder/dag_${k}_knockout.npz" ); do
            [ -f "$f" ] || { echo "[FAIL] $what: $f missing, see $log"; return 1; }
        done
        if [ "$KEEP_RAW" != "1" ] && [ -f "$folder/dag_${k}/data.npy" ]; then
            echo "[FAIL] $what: dag_${k} raw arrays were not pruned, see $log"; return 1
        fi
    done
    echo "[DONE] $tag/$folder$( [ "$dk" != "0" ] && echo "/dag_$dk")"
}

# --- Job pool: MAX_JOBS slots, at most MAX_BIG_JOBS of them big; a big job that finds no big slot waits in the queue
#     while smaller jobs behind it start ---
fail=0
big_pids=()
n_big_running() {
    local alive=() p
    for p in ${big_pids[@]+"${big_pids[@]}"}; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
    big_pids=(${alive[@]+"${alive[@]}"})
    echo "${#big_pids[@]}"
}
reap_one() { wait -n || fail=1; }

pending=("${JOBS[@]}")
while [ "${#pending[@]}" -gt 0 ]; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do reap_one; done
    started=0; rest=()
    nbig="$(n_big_running)"
    for j in "${pending[@]}"; do
        read -r g nodes dags ds dk <<< "$j"
        if [ "$started" -eq 0 ] && { [ "$nodes" -lt "$BIG_NODES" ] || [ "$nbig" -lt "$MAX_BIG_JOBS" ]; }; then
            echo "[START] $g p$nodes $ds ($(dag_label "$dk" "$dags"))"
            run_one "$g" "$nodes" "$dags" "$ds" "$dk" &
            [ "$nodes" -ge "$BIG_NODES" ] && big_pids+=("$!")
            started=1
        else
            rest+=("$j")
        fi
    done
    pending=(${rest[@]+"${rest[@]}"})
    # nothing startable (only big jobs left and all big slots taken): wait for a job to finish
    [ "$started" -eq 0 ] && reap_one
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do reap_one; done

[ "$fail" -eq 0 ] && echo "All done: $OUT_ROOT" || echo "Some jobs failed; see the logs/ folder of each data tag" >&2
exit $fail
