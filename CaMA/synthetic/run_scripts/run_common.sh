#!/bin/bash
# Shared body of the CLEAR synthetic causal-discovery sweep. Run one of the wrappers, which set the graph type and
# then source this file, or run it directly with GRAPH_TAGS="e1_erdos e2_sf ..." to put several graphs' jobs into ONE
# shared queue (run_all.sh does this, so no GPU waits for one graph's last job before the next graph starts):
#   run_e1_erdos.sh   Erdos-Renyi, expected degree 1     data: <DATA_BASE>/e1_erdos
#   run_e2_erdos.sh   Erdos-Renyi, expected degree 2     data: <DATA_BASE>/e2_erdos
#   run_e4_erdos.sh   Erdos-Renyi, expected degree 4     data: <DATA_BASE>/e4_erdos
#   run_e1_sf.sh      Barabasi-Albert, 1 parent/node     data: <DATA_BASE>/e1_sf
#   run_e2_sf.sh      Barabasi-Albert, 2 parents/node    data: <DATA_BASE>/e2_sf
#   run_all.sh        all five, pooled per size pass (10/50/100, then 500)
# (the data comes from ../data_generation/generate_<graph>.sh).
#
# Input: <DATA_ROOT>/data_p<N>_..._<dataset>/dag_<k>_<INTERV>.npz, INTERV = shifted (N(2,1) targets, default) or
# knockout (N(0,1) targets; same graph, mechanisms and observational data). Every such file is run, nothing else is
# assumed about the folder (no fixed number of DAGs). A file is used only once its DAG is complete: dag_<k>/provenance.json
# lists it (the converter records the npz files there only after writing them), so data still being generated is
# reported [NOT READY] and picked up by a later rerun.
# What it runs: for every dataset (linear_var_gaussian, anm_var_gaussian, nn_nn) x node size (10/50/100/500) x
# dag_<k>_<INTERV>.npz x loss (default nll only; LOSSES="nll mse" for both), one job = Phase 1 (pretraining) then Phase 2
# (graph learning) on the same GPU. One worker per GPU pulls jobs from a shared queue, smallest graphs first (10, 50, 100, then 500 nodes; a
# 500-node job takes ~53 min, the rest 1-3). run_all.sh runs every graph's small sizes before any 500-node job.
#
# Settings: identical to the earlier iclr/experiments/synthetic/full_int runs --
#   Phase 1 = run_pretrained_transformers_qknorm.sh sigmoid <loss>:
#     --model_type full --num_layers 1 --sigmoid_attn --sigmoid_logn_bias --sigmoid_qk_norm
#     --lr 5e-3 --batch_size 128 --pretrain_iters 100 --warmup_frac 0.1 --graph_epochs 0 --seed 42 --save_model
#     --no_wandb --compile_model --no-autocast_bf16
#   Phase 2 = run_graph_learning.sh sigmoid_qknorm_approx none <loss> (with APPROX_K, as run_graph_learning_k1.sh):
#     --model_type full --num_layers 1 --sigmoid_attn --sigmoid_logn_bias --sigmoid_qk_norm
#     --reward_mode gradient_approx --exact_theta --num_graphs K --max_graph_stacking min(stack, K)
#     --lr 5e-3 --batch_size 128 --graph_iters 100 --freeze_gamma_epochs 5 --lr_gamma 0.02 --lr_theta 0.1 --seed 42
#     --save_model --no_wandb --compile_model --no-autocast_bf16
#   Loss flags: nll = Gaussian NLL for linear/anm, Deep Sigmoidal Flow NLL (--use_flow_model) for nn_nn;
#               mse = --loss_type mse for every dataset.
#   Per node size:  nodes hidden heads P1-epochs  lambda_sparse stack graph_epochs
#                     10     64    4      50         0.004       200       15
#                     50    128    4      50         0.01        100       20
#                    100    128    4      75         0.01         25       30
#                    500    256    8     100         0.01          3       60
# Only the data (the CLEAR datasets, already standardized by the generator -- so no scaling here) and the output
# folder differ.
#
# Output (per graph): $OUT_ROOT/pretrained/<data_name>/dag_<k>/                                      (pretrained_model.pt, ...)
#         $OUT_ROOT/graph_learning/<data_name>/dag_<k>/  (metrics_log.json, timing.json, ...)
#         (loss nll, K=1; other settings: pretrained_<loss>/, graph_learning_<loss>_k<K>/)
#         default OUT_ROOT = <OUT_BASE>/<graph tag>/<INTERV>; the code version used (and the data generator commit)
#         is appended to $OUT_ROOT/code_version.txt.
# Timing: every job writes <graph_learning dir>/timing.json and a row in $OUT_ROOT/job_times.csv (GPU, start / end,
# Phase 1 / Phase 2 / total wall-clock seconds, status).
# Stale results: Phase 1 checkpoints are reused only if their args.json has this job's --graph_file (so results and
# checkpoints made from other data, e.g. the pre-fix CLEAR data under /home/.../CaMA_CLEAR, are never picked up). Keep
# OUT_BASE separate from those older runs anyway: a finished Phase 2 is recognized by its metrics_log.json alone.
# Resumable: a finished Phase 1 (pretrained_model.pt) or Phase 2 (non-empty metrics_log.json) is skipped, so rerun the
# same command after an interruption, or once more data has been generated. A missing dataset folder is reported
# ([NO DATA]) and skipped.
#
# Environment overrides:
#   LOSSES="nll"  (default; LOSSES="nll mse" adds the MSE runs)  APPROX_K=1  NODE_SIZES="10 50 100 500"
#   DATASETS="linear_var_gaussian anm_var_gaussian nn_nn"
#   GPU_LIST="1 2 3"   (default: every GPU with >= MIN_FREE_MIB=20000 MiB free when the sweep starts)
#   PARTIAL_INTERV_FRAC=1 (fraction of nodes whose interventional data is kept; < 1 -> <graph>/<INTERV>_int<pct>/)
#   INTERV=shifted|knockout   GRAPH_TAGS="<graph> ..." (several graphs in one queue; default: the wrapper's GRAPH_TAG)
#   DATA_BASE=/data/linjeffe/CaMA/synthetic  OUT_BASE=/data/linjeffe/CaMA/experiments/synthetic/CaMA  CODE
#   (hosts without /data, uhler10-12: /home/linjeffe/projects/CaMA/data/synthetic and .../experiments/synthetic/CaMA;
#    anywhere else: CaMA/synthetic/data and CaMA/synthetic/experiments/CaMA in this repository)
#   CONDA_ENV=grn_transform ("" = use the current python3)
#   DATA_ROOT, OUT_ROOT (single graph only: override that graph's data / output folder)
#   (CODE = the iclr train_then_discover.py)
#   FORCE=1 (rerun Phase 2 even if done)   DRY_RUN=1 (list jobs + print the first commands)
#   DATASET_GROUPS="linear_var_gaussian,nn_nn anm_var_gaussian"   run whole groups in this order (default: one group)
#   ALLOW_OLD_CODE=1 (run even if CODE predates commit 3a20e2c, i.e. has the old SHD definition)
#   LAMBDA_SPARSE=<x>  Phase 2 --lambda_sparse for every node size (default: the per-size value in the table above)
#   P1_BASE=<dir>      keep Phase 1 checkpoints under <dir>/<graph>/<INTERV>/pretrained* instead of OUT_ROOT (Phase 1
#                      does not depend on lambda, so a lambda sweep can pretrain once and share the checkpoints)
# Example:  ./run_e1_erdos.sh        DRY_RUN=1 ./run_e2_sf.sh        INTERV=knockout GPU_LIST="4 5 6 7" ./run_e4_erdos.sh

set -u

GRAPH_TAGS="${GRAPH_TAGS:-${GRAPH_TAG:-}}"
[ -n "$GRAPH_TAGS" ] || { echo "set GRAPH_TAG (wrappers do) or GRAPH_TAGS" >&2; exit 1; }
read -r -a GRAPHS_ARR <<< "$GRAPH_TAGS"
for g in "${GRAPHS_ARR[@]}"; do
    case "$g" in e1_erdos|e2_erdos|e4_erdos|e1_sf|e2_sf) ;; *) echo "unknown graph '$g'" >&2; exit 1 ;; esac
done
if [ "${#GRAPHS_ARR[@]}" -gt 1 ] && { [ -n "${DATA_ROOT:-}" ] || [ -n "${OUT_ROOT:-}" ]; }; then
    echo "DATA_ROOT / OUT_ROOT override a single graph's folders; with several GRAPH_TAGS use DATA_BASE / OUT_BASE" >&2; exit 1
fi

INTERV="${INTERV:-shifted}"
case "$INTERV" in shifted|knockout) ;; *) echo "INTERV must be shifted or knockout, got '$INTERV'" >&2; exit 1 ;; esac
# uhler8 keeps data and results on /data; uhler10-12 have no /data and keep them in the home folder; anywhere
# else, data and results go inside this repository (CaMA/synthetic/data, CaMA/synthetic/experiments).
RC_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYN_DIR="$(cd "$RC_HERE/.." && pwd)"
if [ -d /data/linjeffe/CaMA/synthetic ]; then DEF_ROOT=/data/linjeffe/CaMA; DEF_DATA=$DEF_ROOT/synthetic; DEF_OUT=$DEF_ROOT/experiments/synthetic/CaMA
elif [ -d /home/linjeffe/projects/CaMA ]; then DEF_ROOT=/home/linjeffe/projects/CaMA; DEF_DATA=$DEF_ROOT/data/synthetic; DEF_OUT=$DEF_ROOT/experiments/synthetic/CaMA
else DEF_DATA=$SYN_DIR/data; DEF_OUT=$SYN_DIR/experiments/CaMA; fi
DATA_BASE="${DATA_BASE:-$DEF_DATA}"
OUT_BASE="${OUT_BASE:-$DEF_OUT}"
# Partial interventions: keep interventional data for only this fraction of the nodes (train_then_discover.py
# --partial_interv_frac; the dropped nodes are seeded by the dataset folder name, so every DAG of a dataset and both
# phases drop the same ones; 0 = observational only, which turns on --gamma_only). Results of a fraction < 1 go to
# <graph>/<INTERV>_int<percent>/ (e.g. shifted_int25), never into the full-intervention <graph>/<INTERV>/.
PARTIAL_INTERV_FRAC="${PARTIAL_INTERV_FRAC:-1}"
PARTIAL_TAG="$(python3 -c "import sys; f=float(sys.argv[1]); assert 0 <= f <= 1; print('' if f == 1 else f'_int{round(f*100):d}')" "$PARTIAL_INTERV_FRAC")" \
    || { echo "PARTIAL_INTERV_FRAC must be in [0, 1], got '$PARTIAL_INTERV_FRAC'" >&2; exit 1; }
PARTIAL_FLAGS=(); [ -n "$PARTIAL_TAG" ] && PARTIAL_FLAGS=(--partial_interv_frac "$PARTIAL_INTERV_FRAC")
data_root_of() { if [ -n "${DATA_ROOT:-}" ]; then echo "$DATA_ROOT"; else echo "$DATA_BASE/$1"; fi; }
out_root_of()  { if [ -n "${OUT_ROOT:-}" ];  then echo "$OUT_ROOT";  else echo "$OUT_BASE/$1/$INTERV$PARTIAL_TAG"; fi; }
# The model: this repository's CaMA/model if present, else the iclr checkout on the clusters.
if [ -f "$SYN_DIR/../model/train_then_discover.py" ]; then DEF_CODE="$(cd "$SYN_DIR/../model" && pwd)/train_then_discover.py"
else DEF_CODE=/home/linjeffe/modules/GRNTransformer/iclr/model/train_then_discover.py; fi
CODE="${CODE:-$DEF_CODE}"
read -r -a LOSSES_ARR <<< "${LOSSES:-nll}"
APPROX_K="${APPROX_K:-1}"
read -r -a NODE_SIZES_ARR <<< "${NODE_SIZES:-10 50 100 500}"
read -r -a DATASETS_ARR <<< "${DATASETS:-linear_var_gaussian anm_var_gaussian nn_nn}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
COMMON_FLAGS=(--compile_model --no-autocast_bf16)   # torch.compile on, bf16 off (as in the earlier sweeps)
ATTN_FLAGS=(--sigmoid_attn --sigmoid_logn_bias --sigmoid_qk_norm)

for l in "${LOSSES_ARR[@]}"; do case "$l" in nll|mse) ;; *) echo "unknown loss '$l' (nll, mse)" >&2; exit 1 ;; esac; done
for d in "${DATASETS_ARR[@]}"; do
    case "$d" in linear_var_gaussian|anm_var_gaussian|nn_nn) ;; *) echo "unknown dataset '$d'" >&2; exit 1 ;; esac
done

# Output folders: <OUT_ROOT>/pretrained/<data_name>/<dag> and <OUT_ROOT>/graph_learning/<data_name>/<dag> for the
# default run (loss nll, K=1); another loss / K gets its own suffixed folders (pretrained_<loss>,
# graph_learning_<loss>_k<K>) so runs with different settings never share a folder.
p1_dir_of() { local s="" r; [ "$2" != nll ] && s="_$2"                                                          # <graph> <loss>
              if [ -n "${P1_BASE:-}" ]; then r="$P1_BASE/$1/$INTERV$PARTIAL_TAG"; else r="$(out_root_of "$1")"; fi
              echo "$r/pretrained$s"; }
gl_dir_of() { local s=""; [ "$2" != nll ] && s="_$2"; [ "$APPROX_K" != 1 ] && s="${s:-_$2}_k$APPROX_K"
              echo "$(out_root_of "$1")/graph_learning$s"; }                                                    # <graph> <loss>

# Sets HIDDEN HEADS P1_EPOCHS LAMBDA STACK GRAPH_EPOCHS for a node count (same values as the full_int scripts).
hyperparams_for_nodes() {
    case "$1" in
        10)  HIDDEN=64;  HEADS=4; P1_EPOCHS=50;  LAMBDA=0.004; STACK=200; GRAPH_EPOCHS=15 ;;
        50)  HIDDEN=128; HEADS=4; P1_EPOCHS=50;  LAMBDA=0.01;  STACK=100; GRAPH_EPOCHS=20 ;;
        100) HIDDEN=128; HEADS=4; P1_EPOCHS=75;  LAMBDA=0.01;  STACK=25;  GRAPH_EPOCHS=30 ;;
        500) HIDDEN=256; HEADS=8; P1_EPOCHS=100; LAMBDA=0.01;  STACK=3;   GRAPH_EPOCHS=60 ;;
        *) echo "No settings defined for node count $1" >&2; return 1 ;;
    esac
    [ -n "${LAMBDA_SPARSE:-}" ] && LAMBDA="$LAMBDA_SPARSE"   # lambda sweep override
    [ "$STACK" -gt "$APPROX_K" ] && STACK="$APPROX_K"   # never stack more graphs than are sampled
    return 0
}

# Per-dataset loss flags (same mapping as run_pretrained_transformers_qknorm.sh / run_graph_learning.sh).
loss_flags_for() {   # <loss> <dataset>
    case "$1" in
        mse) echo "--loss_type mse" ;;
        nll) [ "$2" = nn_nn ] && echo "--use_flow_model" || echo "" ;;
    esac
}

# ---------------------------------------------------------------- environment + preflight
# Conda env CONDA_ENV (default grn_transform) if it exists; otherwise the current python3.
CONDA_ENV="${CONDA_ENV-grn_transform}"
if [ "$DRY_RUN" != 1 ] && [ -n "$CONDA_ENV" ] && [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    set +u
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV" 2>/dev/null || echo "conda env '$CONDA_ENV' not found; using $(command -v python3)" >&2
    set -u
fi
# Compilers for torch.compile, as in the earlier sweeps: gcc-12/g++-12 if installed, else the system gcc/g++; if neither
# exists (uhler8 has no g++ at all) the earlier scripts' default /usr/bin/g++-12 is kept, exactly as those runs had it.
if [ -z "${CC:-}" ]; then CC="$(command -v gcc-12 || command -v gcc || echo /usr/bin/gcc-12)"; fi
if [ -z "${CXX:-}" ]; then CXX="$(command -v g++-12 || command -v g++ || echo /usr/bin/g++-12)"; fi
export CC CXX

[ -f "$CODE" ] || { echo "CODE not found: $CODE" >&2; exit 1; }
HAVE_GRAPHS=()
for g in "${GRAPHS_ARR[@]}"; do
    if [ -d "$(data_root_of "$g")" ]; then HAVE_GRAPHS+=("$g")
    else echo "[NO DATA] $g: $(data_root_of "$g") (run ../data_generation/generate_$g.sh)" >&2; fi
done
[ "${#HAVE_GRAPHS[@]}" -gt 0 ] || exit 1
CODE_DIR="$(dirname "$CODE")"
CODE_REV="$(git -C "$CODE_DIR" log -1 --format='%h %ad %s' --date=short 2>/dev/null || echo 'unknown (not a git checkout)')"
# Commit 3a20e2c made SHD pair-level; the earlier full_int K=1 results use that definition. Checked only when CODE is
# a checkout of the research repository (which knows that commit); this repository's CaMA/model already has it.
if git -C "$CODE_DIR" cat-file -e '3a20e2c^{commit}' 2>/dev/null \
   && ! git -C "$CODE_DIR" merge-base --is-ancestor 3a20e2c HEAD 2>/dev/null && [ "${ALLOW_OLD_CODE:-0}" != 1 ]; then
    echo "CODE ($CODE_REV) does not contain commit 3a20e2c (pair-level SHD), so its metrics would not be comparable" >&2
    echo "with the earlier full_int runs. Update the iclr checkout (git pull), or set ALLOW_OLD_CODE=1." >&2
    exit 1
fi

# GPUs: every GPU with enough free memory, unless GPU_LIST is given.
if [ -z "${GPU_LIST:-}" ]; then
    GPU_LIST="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' -v m="${MIN_FREE_MIB:-20000}" '$2 >= m {printf "%s ", $1}')"
    GPU_LIST="${GPU_LIST% }"
    [ -n "$GPU_LIST" ] || { echo "No GPU has ${MIN_FREE_MIB:-20000} MiB free; set GPU_LIST" >&2; exit 1; }
fi
read -r -a GPUS <<< "$GPU_LIST"

# ---------------------------------------------------------------- job list
# A job is "graph|loss|dataset|nodes|data_name|dag_file|dag_label". Smallest node size first: 10, 50, 100, then 500;
# within a size, graphs in GRAPH_TAGS order.
JOBS=(); n_done=0; n_wait=0
mapfile -t SIZES_ASC < <(printf '%s\n' "${NODE_SIZES_ARR[@]}" | sort -n)
for nodes in "${SIZES_ASC[@]}"; do
  for g in "${HAVE_GRAPHS[@]}"; do
    DROOT="$(data_root_of "$g")"
    for ds in "${DATASETS_ARR[@]}"; do
        # Dataset folder: data_p<N>_..._<dataset> (the generator's naming; the middle part depends on the graph type).
        mapfile -t found < <(ls -d "$DROOT"/data_p${nodes}_*_${ds} 2>/dev/null)
        if [ "${#found[@]}" -eq 0 ]; then echo "[NO DATA] $g p$nodes $ds: no data_p${nodes}_*_${ds} in $DROOT"; continue; fi
        if [ "${#found[@]}" -gt 1 ]; then
            echo "$g p$nodes $ds: ${#found[@]} matching data folders in $DROOT, expected one:" >&2; printf '    %s\n' "${found[@]}" >&2; exit 1
        fi
        dir="${found[0]}"; name="$(basename "$dir")"
        # Every input in the folder: dag_<k>_<INTERV>.npz, once its DAG is complete (listed in dag_<k>/provenance.json).
        mapfile -t dag_files < <(ls "$dir"/dag_*_"$INTERV".npz 2>/dev/null | grep -E "/dag_[0-9]+_${INTERV}\.npz\$" | sort -V)
        if [ "${#dag_files[@]}" -eq 0 ]; then echo "[NO DATA] $g $name: no dag_*_${INTERV}.npz"; continue; fi
        for f in "${dag_files[@]}"; do
            dag="$(basename "$f" "_${INTERV}.npz")"   # dag_<k>
            if ! grep -q "\"$(basename "$f")\"" "$dir/$dag/provenance.json" 2>/dev/null; then
                echo "[NOT READY] $g $name/$dag: still being generated"; n_wait=$((n_wait + ${#LOSSES_ARR[@]})); continue
            fi
            for loss in "${LOSSES_ARR[@]}"; do
                m="$(gl_dir_of "$g" "$loss")/$name/$dag/metrics_log.json"
                if [ "$FORCE" != 1 ] && [ -s "$m" ] && [ "$(head -c 2 "$m")" != "[]" ]; then n_done=$((n_done + 1)); continue; fi
                JOBS+=("$g|$loss|$ds|$nodes|$name|$f|$dag")
            done
        done
    done
  done
done
# Order: dataset group (DATASET_GROUPS), then node size (smallest first), then loss (nll before mse, as in the earlier
# sweeps). DATASET_GROUPS = space-separated groups of comma-separated datasets, e.g.
# "linear_var_gaussian,nn_nn anm_var_gaussian" runs every linear and nn_nn job before any anm job. Default: one group.
DATASET_GROUPS="${DATASET_GROUPS:-$(IFS=,; echo "${DATASETS_ARR[*]}")}"
mapfile -t JOBS < <(printf '%s\n' "${JOBS[@]+"${JOBS[@]}"}" | awk -F'|' 'NF' \
    | awk -F'|' -v L="${LOSSES_ARR[*]}" -v G="$DATASET_GROUPS" '
        BEGIN { n = split(L, a, " "); for (i = 1; i <= n; i++) r[a[i]] = i
                m = split(G, grp, " "); for (i = 1; i <= m; i++) { k = split(grp[i], d, ","); for (j = 1; j <= k; j++) gr[d[j]] = i } }
        { print (($3 in gr) ? gr[$3] : 99), $4, r[$2], NR, $0 }' \
    | sort -k1,1n -k2,2n -k3,3n -k4,4n | cut -d' ' -f5-)

echo "CLEAR sweep ${HAVE_GRAPHS[*]} ($INTERV$( [ -n "$PARTIAL_TAG" ] && echo ", partial_interv_frac=$PARTIAL_INTERV_FRAC")): K=$APPROX_K, losses ${LOSSES_ARR[*]}, ${#JOBS[@]} job(s) to run, $n_done already done, $n_wait waiting for data"
for g in "${HAVE_GRAPHS[@]}"; do echo "  $g: data $(data_root_of "$g")   out $(out_root_of "$g")"; done
echo "  code $CODE ($CODE_REV)"
echo "  GPUs ${GPUS[*]}   CC=$CC CXX=$CXX"

# ---------------------------------------------------------------- commands
build_cmds() {   # <graph> <loss> <dataset> <nodes> <name> <dag_file> <dag_label>  -> sets P1_DIR P1_CMD GL_DIR GL_CMD
    local g="$1" loss="$2" ds="$3" nodes="$4" name="$5" f="$6" dag="$7" lf
    hyperparams_for_nodes "$nodes" || return 1
    # shellcheck disable=SC2207
    lf=($(loss_flags_for "$loss" "$ds"))
    P1_DIR="$(p1_dir_of "$g" "$loss")/$name/$dag"
    GL_DIR="$(gl_dir_of "$g" "$loss")/$name/$dag"
    P1_CMD=(python3 -u "$CODE" --graph_file "$f" --save_path "$P1_DIR" --model_type full --num_layers 1
            "${ATTN_FLAGS[@]}" ${lf[@]+"${lf[@]}"} --hidden_size "$HIDDEN" --num_heads "$HEADS"
            --lr 5e-3 --batch_size 128 --pretrain_epochs "$P1_EPOCHS" --pretrain_iters 100 --warmup_frac 0.1
            --graph_epochs 0 --seed 42 --save_model --no_wandb "${COMMON_FLAGS[@]}" ${PARTIAL_FLAGS[@]+"${PARTIAL_FLAGS[@]}"})
    GL_CMD=(python3 -u "$CODE" --graph_file "$f" --save_path "$GL_DIR" --model_type full --num_layers 1
            "${ATTN_FLAGS[@]}" ${lf[@]+"${lf[@]}"} --reward_mode gradient_approx --exact_theta
            --hidden_size "$HIDDEN" --num_heads "$HEADS" --lr 5e-3 --batch_size 128
            --pretrained_model_path "$P1_DIR/pretrained_model.pt"
            --graph_epochs "$GRAPH_EPOCHS" --graph_iters 100 --num_graphs "$APPROX_K" --max_graph_stacking "$STACK"
            --lambda_sparse "$LAMBDA" --freeze_gamma_epochs 5 --lr_gamma 0.02 --lr_theta 0.1
            --seed 42 --save_model --no_wandb "${COMMON_FLAGS[@]}" ${PARTIAL_FLAGS[@]+"${PARTIAL_FLAGS[@]}"})
}

# Does an existing checkpoint match what this job needs (same input file, loss type, flow model, QK norm, -log(N) bias)?
ckpt_ok() {   # <ckpt_dir> <loss> <dataset> <graph_file>
    python3 - "$1/args.json" "$2" "$3" "$4" "$PARTIAL_INTERV_FRAC" <<'PY'
import json, os, sys
path, loss, ds, graph_file, frac = sys.argv[1:6]
a = json.load(open(path))
got = (os.path.realpath(a.get("graph_file", "")), a.get("loss_type", "nll"), bool(a.get("use_flow_model")),
       bool(a.get("sigmoid_qk_norm")), bool(a.get("sigmoid_logn_bias")), float(a.get("partial_interv_frac", 1.0)))
want = (os.path.realpath(graph_file), loss, loss == "nll" and ds == "nn_nn", True, True, float(frac))
sys.exit(0 if got == want else print(f"checkpoint {path}: (graph_file, loss_type, use_flow_model, qk_norm, logn_bias, "
                                     f"partial_interv_frac)={got}, need {want}") or 1)
PY
}

if [ "$DRY_RUN" = 1 ]; then
    echo "[DRY RUN] jobs in queue order, by (nodes, graph, loss):"
    printf '%s\n' "${JOBS[@]+"${JOBS[@]}"}" | awk -F'|' 'NF{print "  p"$4" "$1" "$2}' | uniq -c
    if [ "${#JOBS[@]}" -gt 0 ]; then
        IFS='|' read -r g loss ds nodes name f dag <<< "${JOBS[0]}"; build_cmds "$g" "$loss" "$ds" "$nodes" "$name" "$f" "$dag"
        echo "[DRY RUN] first job ($g $loss $name/$dag):"; echo "  Phase 1: ${P1_CMD[*]}"; echo "  Phase 2: ${GL_CMD[*]}"
    fi
    exit 0
fi

[ "${#JOBS[@]}" -gt 0 ] || { echo "Nothing to do."; exit 0; }

DATA_REV="$(IFS='|' read -r _ _ _ _ _ f0 dag0 <<< "${JOBS[0]}"; python3 -c 'import json,sys; c=json.load(open(sys.argv[1]))["code"]; print(c.get("git_commit") or "unknown", "dirty" if c.get("git_dirty_files") else "")' "$(dirname "$f0")/$dag0/provenance.json" 2>/dev/null || echo unknown)"
for g in $(printf '%s\n' "${JOBS[@]}" | cut -d'|' -f1 | sort -u); do
    mkdir -p "$(out_root_of "$g")"
    echo "$(date '+%F %T')  $(hostname -s)  K=$APPROX_K  $INTERV  $CODE  $CODE_REV  data=$(data_root_of "$g") generator=$DATA_REV  pooled=[${HAVE_GRAPHS[*]}] sizes=[${NODE_SIZES_ARR[*]}]" >> "$(out_root_of "$g")/code_version.txt"
done

# ---------------------------------------------------------------- queue + workers
mkdir -p "$OUT_BASE"
QUEUE="$OUT_BASE/.queue.$INTERV.$$"; IDX="$QUEUE.idx"; LOCK="$QUEUE.lock"; FAILED="$QUEUE.failed"
printf '%s\n' "${JOBS[@]}" > "$QUEUE"; echo 0 > "$IDX"; : > "$FAILED"
pop() { ( flock -x 200; i=$(cat "$IDX"); if [ "$i" -lt "$(wc -l < "$QUEUE")" ]; then sed -n "$((i + 1))p" "$QUEUE"; echo $((i + 1)) > "$IDX"; fi ) 200>"$LOCK"; }

run_job() {   # <gpu> <job line>
    local gpu="$1" g loss ds nodes name f dag t0 t1 t2 p1_sec status=ok
    IFS='|' read -r g loss ds nodes name f dag <<< "$2"
    build_cmds "$g" "$loss" "$ds" "$nodes" "$name" "$f" "$dag" || return 1
    t0=$(date +%s)
    if [ -f "$P1_DIR/pretrained_model.pt" ]; then
        ckpt_ok "$P1_DIR" "$loss" "$ds" "$f" || return 1
        p1_sec=reused
    else
        mkdir -p "$P1_DIR"
        echo "[GPU $gpu] $(date +%H:%M) Phase 1  $g $loss $name/$dag (hidden=$HIDDEN epochs=$P1_EPOCHS)"
        if ! { CUDA_VISIBLE_DEVICES="$gpu" "${P1_CMD[@]}" > "$P1_DIR/run.log" 2>&1 && [ -f "$P1_DIR/pretrained_model.pt" ]; }; then
            echo "[GPU $gpu] !!! Phase 1 FAILED: $g $loss $name/$dag (see $P1_DIR/run.log)"
            record_time "$g" "$loss" "$ds" "$nodes" "$name" "$dag" "$gpu" "$t0" "$(($(date +%s) - t0))" "" phase1_failed
            return 1
        fi
        p1_sec=$(($(date +%s) - t0))
    fi
    mkdir -p "$GL_DIR"; rm -f "$GL_DIR/metrics_log.json"
    t1=$(date +%s)
    echo "[GPU $gpu] $(date +%H:%M) Phase 2  $g $loss $name/$dag (K=$APPROX_K stack=$STACK lambda=$LAMBDA graph_epochs=$GRAPH_EPOCHS)"
    CUDA_VISIBLE_DEVICES="$gpu" "${GL_CMD[@]}" > "$GL_DIR/run.log" 2>&1 && [ -s "$GL_DIR/metrics_log.json" ] || status=phase2_failed
    t2=$(date +%s)
    record_time "$g" "$loss" "$ds" "$nodes" "$name" "$dag" "$gpu" "$t0" "$p1_sec" "$((t2 - t1))" "$status"
    [ "$status" = ok ] || { echo "[GPU $gpu] !!! Phase 2 FAILED: $g $loss $name/$dag (see $GL_DIR/run.log)"; return 1; }
    echo "[GPU $gpu] $(date +%H:%M) done     $g $loss $name/$dag (phase1 $( [ "$p1_sec" = reused ] && echo reused || echo "${p1_sec}s"), phase2 $((t2 - t1))s)"
}

# Wall-clock timing of one job: <GL_DIR>/timing.json, plus one row in <OUT_ROOT of the graph>/job_times.csv (appended
# under a lock, so the GPU workers never interleave rows). phase1_seconds = "reused" when an existing checkpoint was used.
record_time() {   # <graph> <loss> <dataset> <nodes> <name> <dag> <gpu> <start epoch> <phase1 s|reused> <phase2 s> <status>
    local g="$1" loss="$2" ds="$3" nodes="$4" name="$5" dag="$6" gpu="$7" t0="$8" p1="$9" p2="${10}" st="${11}"
    local now total csv start end
    now=$(date +%s); total=$((now - t0))
    start="$(date -d "@$t0" '+%F %T' 2>/dev/null || date -r "$t0" '+%F %T')"
    end="$(date -d "@$now" '+%F %T' 2>/dev/null || date -r "$now" '+%F %T')"
    mkdir -p "$GL_DIR"
    printf '{"graph": "%s", "interv": "%s", "dataset": "%s", "nodes": %s, "data_name": "%s", "dag": "%s", "loss": "%s", "gpu": "%s", "host": "%s", "start": "%s", "end": "%s", "phase1_seconds": %s, "phase2_seconds": %s, "total_seconds": %s, "status": "%s"}\n' \
        "$g" "$INTERV" "$ds" "$nodes" "$name" "$dag" "$loss" "$gpu" "$(hostname -s)" "$start" "$end" \
        "$( [ "$p1" = reused ] && echo '"reused"' || echo "$p1")" "${p2:-null}" "$total" "$st" > "$GL_DIR/timing.json"
    csv="$(out_root_of "$g")/job_times.csv"
    (
        flock -x 201
        [ -s "$csv" ] || echo "graph,interv,dataset,nodes,data_name,dag,loss,gpu,host,start,end,phase1_seconds,phase2_seconds,total_seconds,status" > "$csv"
        echo "$g,$INTERV,$ds,$nodes,$name,$dag,$loss,$gpu,$(hostname -s),$start,$end,$p1,${p2:-},$total,$st" >> "$csv"
    ) 201>"$csv.lock"
}

worker() {   # one per GPU; stops taking jobs after FAIL_LIMIT (default 3) failures in a row on this GPU
    local gpu="$1" job consec=0
    while job="$(pop)"; [ -n "$job" ]; do
        if run_job "$gpu" "$job"; then consec=0; else
            consec=$((consec + 1)); echo "$job (GPU $gpu)" >> "$FAILED"
            if [ "${FAIL_LIMIT:-3}" -gt 0 ] && [ "$consec" -ge "${FAIL_LIMIT:-3}" ]; then
                echo "[GPU $gpu] !!! removed after $consec failed jobs in a row; the other GPUs continue"; return 1
            fi
        fi
    done
}

trap 'echo "Interrupted; stopping workers." >&2; kill $(jobs -p) 2>/dev/null; rm -f "$QUEUE" "$IDX" "$LOCK"; exit 130' INT TERM
pids=(); for g in "${GPUS[@]}"; do worker "$g" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
unrun=$(( $(wc -l < "$QUEUE") - $(cat "$IDX") )); nfail=$(wc -l < "$FAILED")
rm -f "$QUEUE" "$IDX" "$LOCK"
rc=0
[ "$unrun" -gt 0 ] && { echo "!!! $unrun job(s) never ran (every GPU was removed); rerun to resume."; rc=1; }
[ "$nfail" -gt 0 ] && { echo "!!! $nfail job(s) failed; rerun to retry them:"; sed 's/^/    /' "$FAILED"; rc=1; }
rm -f "$FAILED"
echo "Done: ${HAVE_GRAPHS[*]} ($INTERV, nodes ${NODE_SIZES_ARR[*]}; exit $rc). Results under $OUT_BASE/<graph>/$INTERV"
exit $rc
